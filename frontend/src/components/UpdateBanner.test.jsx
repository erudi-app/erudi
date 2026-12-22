// @vitest-environment jsdom
/**
 * The update banner (#563): one phase per updater state, driven through the
 * preload bridge only.
 *
 * - available: a version was found and nothing downloads on its own -- the
 *   banner names it and offers Download;
 * - downloading: a progress bar, dismissible (the download goes on);
 * - ready: the update is on disk -- Install now.
 *
 * A dismissed banner stays dismissed for that version until the next launch:
 * the periodic check does not bring it back.
 */
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, act, waitFor } from "@testing-library/react";

import UpdateBanner from "./UpdateBanner.jsx";

let handler;
let cleanupIPC;

beforeEach(() => {
  handler = null;
  cleanupIPC = vi.fn();
  window.updaterAPI = {
    onUpdaterEvent: vi.fn((callback) => {
      handler = callback;
      return cleanupIPC;
    }),
    installNow: vi.fn(),
    downloadNow: vi.fn().mockResolvedValue({ ok: true }),
  };
});

afterEach(() => {
  cleanup();
  delete window.updaterAPI;
});

const emit = (payload) => {
  act(() => {
    handler(payload);
  });
};

const DISMISS = "Dismiss update notification";

describe("UpdateBanner placement", () => {
  it("sits below the page headers, never over the composer or a header control", () => {
    const { container } = render(<UpdateBanner />);
    emit({ event: "update-available", version: "1.2.0", downloading: false });

    const classes = container.firstChild.className.split(/\s+/);
    expect(classes).toContain("top-28");
    expect(classes).toContain("right-4");
    expect(classes.some((c) => c.startsWith("bottom-"))).toBe(false);
  });
});

describe("UpdateBanner phases", () => {
  it("renders nothing until an updater event arrives", () => {
    const { container } = render(<UpdateBanner />);
    expect(container.firstChild).toBeNull();
  });

  it("names the version and offers Download when nothing downloads on its own", () => {
    render(<UpdateBanner />);
    emit({ event: "update-available", version: "1.2.0", downloading: false });

    expect(screen.getByText("v1.2.0")).toBeDefined();
    expect(screen.getByText(/available/)).toBeDefined();
    expect(document.body.textContent).not.toMatch(/downloading/i);
    expect(screen.getByRole("button", { name: "Download" })).toBeDefined();
    expect(screen.getByLabelText(DISMISS)).toBeDefined();
  });

  it("downloads only when Download is pressed", async () => {
    render(<UpdateBanner />);
    emit({ event: "update-available", version: "1.2.0", downloading: false });
    expect(window.updaterAPI.downloadNow).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "Download" }));

    expect(window.updaterAPI.downloadNow).toHaveBeenCalledTimes(1);
    expect(await screen.findByText(/Downloading/)).toBeDefined();
  });

  it("goes back to Download when the download could not start", async () => {
    window.updaterAPI.downloadNow.mockResolvedValue({ ok: false, reason: "error" });
    render(<UpdateBanner />);
    emit({ event: "update-available", version: "1.2.0", downloading: false });

    fireEvent.click(screen.getByRole("button", { name: "Download" }));

    await waitFor(() => expect(screen.getByRole("button", { name: "Download" })).toBeDefined());
  });

  it("shows progress with a bar and a dismiss that hides it until ready", () => {
    render(<UpdateBanner />);
    emit({ event: "update-available", version: "1.2.0", downloading: true });
    // Downloading straight away: no Download button to press.
    expect(screen.queryByRole("button", { name: "Download" })).toBeNull();
    emit({ event: "download-progress", percent: 60 });

    expect(screen.getByText(/Downloading/)).toBeDefined();
    expect(screen.getByText("60%")).toBeDefined();
    expect(screen.getByText("v1.2.0")).toBeDefined();
    expect(document.querySelector('[style*="width: 60%"]')).not.toBeNull();

    const { container } = { container: document.body };
    fireEvent.click(screen.getByLabelText(DISMISS));
    expect(container.textContent).not.toMatch(/Downloading/);
    expect(window.updaterAPI.downloadNow).not.toHaveBeenCalled();

    emit({ event: "update-downloaded", version: "1.2.0" });
    expect(screen.getByText(/ready/)).toBeDefined();
  });

  it("offers Install now once the update is ready", () => {
    render(<UpdateBanner />);
    emit({ event: "update-downloaded", version: "1.2.0" });

    expect(screen.getByText(/ready/)).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "Install now" }));
    expect(window.updaterAPI.installNow).toHaveBeenCalledTimes(1);
  });
});

describe("UpdateBanner dismissal", () => {
  it("stays dismissed for that version when the periodic check finds it again", () => {
    const { container } = render(<UpdateBanner />);
    emit({ event: "update-available", version: "1.2.0", downloading: false });

    fireEvent.click(screen.getByLabelText(DISMISS));
    expect(container.firstChild).toBeNull();

    emit({ event: "update-available", version: "1.2.0", downloading: false });
    expect(container.firstChild).toBeNull();
    emit({ event: "update-downloaded", version: "1.2.0" });
    expect(container.firstChild).toBeNull();
  });

  it("comes back for a newer version", () => {
    const { container } = render(<UpdateBanner />);
    emit({ event: "update-available", version: "1.2.0", downloading: false });
    fireEvent.click(screen.getByLabelText(DISMISS));
    expect(container.firstChild).toBeNull();

    emit({ event: "update-available", version: "1.3.0", downloading: false });
    expect(screen.getByText("v1.3.0")).toBeDefined();
  });
});

describe("UpdateBanner bridge wiring", () => {
  it("subscribes through the preload bridge and cleans up on unmount", () => {
    const { unmount } = render(<UpdateBanner />);
    expect(window.updaterAPI.onUpdaterEvent).toHaveBeenCalledTimes(1);

    unmount();
    expect(cleanupIPC).toHaveBeenCalledTimes(1);
  });

  it("renders nothing and does not throw outside Electron", () => {
    delete window.updaterAPI;
    const { container } = render(<UpdateBanner />);
    expect(container.firstChild).toBeNull();
  });

  it("listens to no window-level test channel", () => {
    const { container } = render(<UpdateBanner />);
    act(() => {
      window.dispatchEvent(
        new CustomEvent("__test_updater__", {
          detail: { event: "update-available", version: "1.2.0" },
        })
      );
    });
    expect(container.firstChild).toBeNull();
  });
});
