// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, within } from "@testing-library/react";

// An installed model reads as installed on the search card of the repository
// it was downloaded from (#348). Its local row's `link` is the model's folder,
// so the page joins the two through the `Model ID:` and `Source Repo:` lines
// the backend writes into the row's metadata; the real search panel and card
// render the result.

const { tracedFetchMock } = vi.hoisted(() => ({ tracedFetchMock: vi.fn() }));

vi.mock("../contexts/DownloadModalContext", () => ({
  useDownloadModal: () => ({ open: vi.fn(), completionCount: 0 }),
}));

vi.mock("../services/api/client", () => {
  const apiClient = { get: vi.fn() };
  return { default: apiClient, apiClient, tracedFetch: tracedFetchMock };
});

vi.mock("react-router-dom", () => ({ useNavigate: () => vi.fn() }));
vi.mock("../components/Sidebar", () => ({ default: () => null }));
vi.mock("../components/ConnectionStatus", () => ({ default: () => null }));
vi.mock("../components/MachineReadout", () => ({ default: () => null }));
vi.mock("../components/CategorySections", () => ({ default: () => null }));
vi.mock("../components/CatalogFilters", () => ({ default: () => null }));
vi.mock("../components/ExploreIndex", () => ({ default: () => null }));
vi.mock("../components/ModelCollapsibleSection", async () => {
  const { forwardRef } = await import("react");
  const Section = forwardRef(() => null);
  Section.displayName = "ModelCollapsibleSectionMock";
  return { default: Section };
});
vi.mock("../assets/images/logos/logoerudifinal.png", () => ({ default: "logo.png" }));

import apiClient from "../services/api/client";
import LandingPage from "./LandingPage.jsx";

const REPO = "mlx-community/Some-Model-4bit";

// The search hit as GET /llms/search/huggingface returns it.
const searchHit = {
  link: REPO,
  name: "Some-Model-4bit",
  param_size: 4,
  category: "general",
  downloads: 10,
  likes: 1,
  gated: false,
  pipeline_tag: "text-generation",
  quantized: true,
};

// A finished by-link download as GET /llms/local returns it: its link is the
// folder and its name is the one the download request carried, neither the
// repo id.
const byLinkRow = {
  id: 42,
  name: "Some Model",
  local: 1,
  link: "/data/models/42",
  type: "general",
  param_size: 4,
  quantized: true,
  weights_available: true,
  kb_id: null,
  model_metadata: `Model ID: ${REPO}\nCreated: 2026-03-04T10:00:00+00:00\nSource Repo: ${REPO}\nSize: ~2.1 GB`,
};

// A curated base downloaded from the catalog: its Model ID is the base
// repository, and the quant it fetched is only its Source Repo.
const catalogBaseRow = {
  ...byLinkRow,
  id: 43,
  name: "Some Model Instruct",
  link: "/data/models/43",
  model_metadata: `Model ID: some-org/Some-Model\nSource Repo: ${REPO}\nSize: ~2.1 GB`,
};

let localRows;

const jsonResponse = (payload) => ({ ok: true, status: 200, json: async () => payload });

beforeEach(() => {
  vi.spyOn(window.navigator, "onLine", "get").mockReturnValue(true);
  tracedFetchMock.mockReset();
  tracedFetchMock.mockImplementation(async (url) => {
    if (String(url).endsWith("/llms/local")) return jsonResponse(localRows);
    return jsonResponse([]);
  });
  apiClient.get.mockReset();
  apiClient.get.mockImplementation(async (path) => {
    if (path === "/startup/welcome-popup") return { has_already_displayed: true };
    if (path.startsWith("/llms/search/huggingface")) return [searchHit];
    return {};
  });
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("the search card of an installed model's repository (#348)", () => {
  it.each([
    ["downloaded from the search", byLinkRow],
    ["downloaded from the catalog as a curated base", catalogBaseRow],
  ])("shows Installed for a model %s, and offers no second download", async (_, row) => {
    localRows = [row];
    render(<LandingPage />);
    await waitFor(() =>
      expect(tracedFetchMock).toHaveBeenCalledWith(expect.stringMatching(/\/llms\/local$/))
    );

    const search = screen.getByTestId("hf-search");
    fireEvent.change(within(search).getByTestId("hf-search-input"), {
      target: { value: "some model" },
    });
    fireEvent.click(within(search).getByTestId("hf-search-submit"));

    const results = await within(search).findByTestId("hf-search-results");
    const download = await within(results).findByTestId("catalog-model-download");
    await waitFor(() => expect(download.textContent).toBe("Installed"));
    expect(download.disabled).toBe(true);
  });
});

describe("the installed card of a model downloaded from the search", () => {
  it("shows the parameter count its search card showed", async () => {
    // A by-link row's metadata has no "Parameters:" line: the count is its
    // measured param_size, written as the search card writes it.
    localRows = [{ ...byLinkRow, param_size: 3.754 }];
    render(<LandingPage />);

    expect(await screen.findByText("Parameters: 3.8B")).toBeTruthy();
    expect(screen.queryByText("Parameters: Unknown")).toBeNull();
  });
});
