// @vitest-environment jsdom
import React from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, render, screen, waitFor } from "@testing-library/react";

// A newer catalog the backend applied while the Models page is open (#403):
// the lists are read again behind the cards on screen, which stay until then.

const { tracedFetchMock } = vi.hoisted(() => ({ tracedFetchMock: vi.fn() }));

vi.mock("../contexts/DownloadModalContext", () => ({
  useDownloadModal: () => ({ open: vi.fn() }),
}));
vi.mock("../services/api/client", () => ({
  default: { get: vi.fn(async () => ({})) },
  tracedFetch: tracedFetchMock,
}));
vi.mock("react-router-dom", () => ({ useNavigate: () => vi.fn() }));
vi.mock("../components/ModelCard", () => ({ default: () => null }));
vi.mock("../components/ExploreModelCard", () => ({ default: () => null }));
vi.mock("../components/MachineReadout", () => ({ default: () => null }));
vi.mock("../components/HuggingFaceSearchPanel", () => ({ default: () => null }));
vi.mock("../components/CategorySections", () => ({
  default: ({ models }) => <p data-testid="names">{models.map((m) => m.name).join()}</p>,
}));

import LandingPage from "./LandingPage.jsx";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  delete window.backendAPI;
});

describe("LandingPage and a refreshed catalog", () => {
  it("shows the new catalog without going back to its loading state", async () => {
    vi.spyOn(document, "hasFocus").mockReturnValue(false);
    let emit;
    window.backendAPI = {
      onBackendEvent: (callback) => {
        emit = callback;
        return () => {};
      },
    };
    let name = "Before";
    tracedFetchMock.mockImplementation(async (url) => ({
      ok: true,
      json: async () =>
        String(url).includes("/llms/remote") ? [{ id: 1, name, link: "a/b", is_base: true }] : [],
    }));
    render(<LandingPage />);
    await waitFor(() => expect(screen.getByTestId("names").textContent).toBe("Before"));

    name = "After";
    act(() => emit({ event: "catalog_updated", sequence: 2 }));
    expect(screen.queryByTestId("installed-models-loading")).toBeNull();
    expect(screen.getByTestId("names").textContent).toBe("Before");
    await waitFor(() => expect(screen.getByTestId("names").textContent).toBe("After"));
  });
});
