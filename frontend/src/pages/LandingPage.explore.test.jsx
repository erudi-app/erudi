// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor } from "@testing-library/react";

// Behavior of LandingPage beyond the delete/download suites: the catalog feeds
// the recommendations, the domains and the models of the moment; startup fetch
// failures degrade gracefully; refresh/rebind/delete failures surface in the message modals;
// and the card actions navigate.

const { tracedFetchMock, navigateMock, ctx, logError } = vi.hoisted(() => ({
  logError: vi.fn(),
  tracedFetchMock: vi.fn(),
  navigateMock: vi.fn(),
  ctx: { open: vi.fn(), completionCount: 0 },
}));

vi.mock("../contexts/DownloadModalContext", () => ({
  useDownloadModal: () => ctx,
}));

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn(async () => ({})) },
  apiClient: { get: vi.fn(async () => ({})) },
  tracedFetch: tracedFetchMock,
}));

vi.mock("../utils/logger", () => ({
  createLogger: () => ({ error: logError, warn: vi.fn(), info: vi.fn(), log: vi.fn() }),
}));

vi.mock("react-router-dom", () => ({ useNavigate: () => navigateMock }));

vi.mock("../components/MachineReadout", () => ({ default: () => null }));

vi.mock("../components/ExploreModelCard", () => ({
  default: ({ model, onDownload, onInfo, featured }) => (
    <div>
      <span>{`${featured ? "recommended" : "explore"}:${model.name}`}</span>
      <button onClick={() => onDownload(model)}>{`dl:${model.name}`}</button>
      <button onClick={() => onInfo(model)}>{`info:${model.name}`}</button>
    </div>
  ),
}));

vi.mock("../components/modals/ModelInfoModal", () => ({
  default: ({ isOpen, modelInfo, onClose, installed }) =>
    isOpen ? (
      <div>
        <span>{`info-modal:${modelInfo.name}`}</span>
        <span>{`info-installed:${String(installed)}`}</span>
        <button onClick={onClose}>close-info</button>
      </div>
    ) : null,
}));

vi.mock("../components/modals/MessageModal", () => ({
  default: ({ isOpen, title, message, type, onClose }) =>
    isOpen ? (
      <div>
        <span>{`${title}: ${message}`}</span>
        <button onClick={onClose}>{`close-${type}`}</button>
      </div>
    ) : null,
}));

vi.mock("../components/modals/DeleteModelModal", () => ({
  default: ({ isOpen, onConfirm, onCancel }) =>
    isOpen ? (
      <div>
        <button onClick={onConfirm}>confirm-delete</button>
        <button onClick={onCancel}>cancel-delete</button>
      </div>
    ) : null,
}));

import apiClient from "../services/api/client";
import LandingPage from "./LandingPage.jsx";

// A computer whose window is 1-8B, so 8.96B is the last size that runs.
const official = (id, name, param_size, { position = null, ...facts } = {}) => ({
  id,
  name,
  is_base: true,
  param_size,
  category: "general",
  link: `org/${name}`,
  model_metadata: "size: 4.7 GB",
  catalog_facts: {
    family: "Qwen",
    kind: "general",
    release_date: `2026-0${id}-01T00:00:00+00:00`,
    ranking: position ? { position } : null,
    ...facts,
  },
});
const remoteModels = [
  official(1, "Third", 7, { position: 30 }),
  official(2, "First", 7, { position: 10 }),
  official(3, "Second", 7, { position: 20 }),
  official(4, "Fourth", 7, { position: 40 }),
  official(5, "Heavy", 70, { position: 1 }),
  official(6, "Newest", 7),
  official(7, "Distilled", 7, { kind: "distill" }),
  { id: 103, name: "Communo", is_base: false, param_size: 1, model_metadata: "", link: "x/c" },
];

const baseLocal = {
  id: 5,
  name: "base-model",
  link: "org/base",
  model_metadata: "size: 4.2 GB",
  weights_available: true,
  kb_id: null,
};

const orphanAssistant = {
  id: 9,
  name: "kb-helper",
  link: "org/base",
  kb_id: 3,
  weights_available: false,
  model_metadata: null,
};

const hardware = {
  backend_type: "mlx",
  global_inference_score: 82,
  global_inference_label: "Great",
  raw_inference_score: 70,
  recommended_param_min: 1,
  recommended_param_max: 8,
  largest_model_gb: 24,
};

const jsonResponse = (payload) => ({ ok: true, status: 200, json: async () => payload });

let detailed;

const routes = { local: [], remote: remoteModels };

const defaultFetch = async (url, opts = {}) => {
  const u = String(url);
  if (opts.method === "DELETE") return jsonResponse({});
  if (opts.method === "POST") return jsonResponse({});
  if (u.endsWith("/llms/local")) return jsonResponse(routes.local);
  if (u.endsWith("/llms/remote")) return jsonResponse(routes.remote);
  if (u.endsWith("/hardware/detailed")) return jsonResponse({ hardware: detailed });
  return jsonResponse([]);
};

const localCalls = () =>
  tracedFetchMock.mock.calls.filter(([u, o]) => String(u).endsWith("/llms/local") && !o?.method);

beforeEach(() => {
  routes.local = [];
  routes.remote = remoteModels;
  detailed = { mlx_chip_model: "M3 Pro", total_memory_gb: 36 };
  ctx.open = vi.fn();
  ctx.completionCount = 0;
  navigateMock.mockReset();
  logError.mockReset();
  tracedFetchMock.mockReset();
  tracedFetchMock.mockImplementation(defaultFetch);
  apiClient.get.mockReset();
  apiClient.get.mockImplementation(async (path) => {
    if (path === "/hardware/app_startup") return hardware;
    return {};
  });
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

// `reloadLocalModels` must not sit behind a fixed wait: these tests freeze
// setTimeout (Testing Library's polling keeps its real setInterval) and never
// advance it, so a timer between the action and the reload would hang them.
const freezeTimers = () => vi.useFakeTimers({ toFake: ["setTimeout"] });

const explored = () => screen.queryAllByText(/^explore:/).map((el) => el.textContent.slice(8));

describe("LandingPage sections", () => {
  it("recommends the first three of the ranking that run here, one at a time", async () => {
    render(<LandingPage />);
    expect(await screen.findByText("recommended:First")).toBeTruthy();
    expect(screen.getAllByRole("tab").map((el) => el.textContent)).toEqual([
      "1. First",
      "2. Second",
      "3. Third",
    ]);
  });

  it("recommends the next one in place of a model already installed", async () => {
    routes.local = [{ ...baseLocal, model_metadata: "Model ID: org/First" }];
    render(<LandingPage />);
    expect(await screen.findByText("recommended:Second")).toBeTruthy();
    expect(screen.getAllByRole("tab")).toHaveLength(3);
  });

  it("shows the models of the moment without repeating the recommendations", async () => {
    render(<LandingPage />);
    const moment = await screen.findByTestId("models-of-the-moment");
    expect(moment).toBeTruthy();
    // Newest first among those that run here, then the one that does not; the
    // distilled and the community models are not of the main lineup.
    expect(explored()).toEqual(["Newest", "Fourth", "Heavy"]);
  });

  it("counts the official models of a domain, and opens them in place of the moment", async () => {
    render(<LandingPage />);
    fireEvent.click(await screen.findByRole("button", { name: /^General\s*7$/ }));
    expect(screen.queryByTestId("models-of-the-moment")).toBeNull();
    expect(explored()).toEqual(["Distilled", "Newest", "Fourth", "Second"]);
  });

  it("hides every section that has nothing to show", async () => {
    routes.remote = [];
    render(<LandingPage />);
    await waitFor(() => expect(screen.queryByTestId("catalog-loading")).toBeNull());
    expect(screen.getByTestId("hf-search")).toBeTruthy();
    for (const id of ["installed-models", "recommendations", "models-of-the-moment"]) {
      expect(screen.queryByTestId(id)).toBeNull();
    }
    expect(screen.queryByTestId("domain-chip")).toBeNull();
  });

  it("opens the info modal in the installed state from an installed row only", async () => {
    routes.local = [baseLocal];
    render(<LandingPage />);
    await screen.findByText("base-model");

    // Installed row: no Download offered by the details modal.
    fireEvent.click(screen.getByTitle("Info"));
    expect(await screen.findByText("info-modal:base-model")).toBeTruthy();
    expect(screen.getByText("info-installed:true")).toBeTruthy();
    fireEvent.click(screen.getByText("close-info"));
    await waitFor(() => expect(screen.queryByText(/info-modal:/)).toBeNull());

    // Catalog card of a model not on disk: still downloadable.
    fireEvent.click(await screen.findByText("info:First"));
    expect(await screen.findByText("info-modal:First")).toBeTruthy();
    expect(screen.getByText("info-installed:false")).toBeTruthy();
  });
});

describe("LandingPage download of a model above what runs comfortably", () => {
  const warningFor = async (name) => {
    render(<LandingPage />);
    fireEvent.click(await screen.findByText(`dl:${name}`));
    return ctx.open.mock.calls[0][1].warning;
  };

  it("states its memory against the computer's and the first recommendation", async () => {
    expect(await warningFor("Heavy")).toEqual({
      kind: "tooBig",
      needsGb: 42,
      memoryGb: 36,
      graphicsCard: false,
      alternative: "First",
    });
  });

  it("only says it is slow when the computer can hold it", async () => {
    apiClient.get.mockImplementation(async () => ({ ...hardware, largest_model_gb: 60 }));
    expect(await warningFor("Heavy")).toEqual({ kind: "slow", max: 8, alternative: "First" });
  });

  it("compares with the graphics card's memory on the CUDA engine", async () => {
    detailed = {
      backend_type: "cuda",
      gpu_name: "RTX 4060",
      total_memory_gb: 64,
      vram_total_gb: 8,
    };
    apiClient.get.mockImplementation(async () => ({ ...hardware, backend_type: "cuda" }));
    expect(await warningFor("Heavy")).toMatchObject({ memoryGb: 8, graphicsCard: true });
  });

  it("asks the plain question for a model that runs here", async () => {
    expect(await warningFor("Newest")).toBeNull();
  });

  it("never asks the plain question while the computer is not assessed", async () => {
    apiClient.get.mockRejectedValue(new Error("backend down"));
    detailed = null;
    expect(await warningFor("Heavy")).toEqual({
      kind: "unrated",
      needsGb: 42,
      alternative: undefined,
    });
  });
});

describe("LandingPage startup reads", () => {
  it("survives hardware and machine-detail fetch failures", async () => {
    apiClient.get.mockImplementation(async () => {
      throw new Error("backend down");
    });
    tracedFetchMock.mockImplementation(async (url, opts = {}) => {
      if (String(url).endsWith("/hardware/detailed")) throw new Error("no detail");
      return defaultFetch(url, opts);
    });
    render(<LandingPage />);

    // The page still renders its catalog, newest first, and no error modal
    // pops up. Nothing can be said to run here, so nothing is recommended.
    await waitFor(() => expect(explored()).toEqual(["Newest", "Heavy", "Fourth", "Second"]));
    expect(screen.queryByTestId("recommendations")).toBeNull();
    expect(screen.queryByText(/close-error/)).toBeNull();
  });

  // Answers 503 to the first read of `path`, then the real list.
  const failingOnce = (path) => {
    let failed = false;
    tracedFetchMock.mockImplementation(async (url, opts = {}) => {
      if (!failed && String(url).endsWith(path)) {
        failed = true;
        return { ok: false, status: 503 };
      }
      return defaultFetch(url, opts);
    });
  };

  it.each([
    ["with a model installed", [baseLocal]],
    ["with none", []],
  ])("says the catalog could not be read, logs it, and tries again (%s)", async (_, local) => {
    routes.local = local;
    failingOnce("/llms/remote");
    render(<LandingPage />);
    expect(await screen.findByText("The model catalog could not be loaded.")).toBeTruthy();
    expect(logError).toHaveBeenCalledWith("Failed to fetch the model catalog", expect.anything());
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByText("recommended:First")).toBeTruthy();
    expect(screen.queryByText("The model catalog could not be loaded.")).toBeNull();
  });

  it("says the installed models could not be read, rather than showing none", async () => {
    routes.local = [baseLocal];
    failingOnce("/llms/local");
    render(<LandingPage />);
    expect(await screen.findByText("Your models could not be loaded.")).toBeTruthy();
    // The catalog is read all the same.
    expect(await screen.findByText("recommended:First")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByText("base-model")).toBeTruthy();
    expect(screen.queryByText("Your models could not be loaded.")).toBeNull();
  });

  it("keeps the catalog on screen when a later read fails", async () => {
    render(<LandingPage />);
    fireEvent.click(await screen.findByText("dl:First"));
    tracedFetchMock.mockImplementation(async () => ({ ok: false, status: 503 }));
    ctx.open.mock.calls[0][1].onError();
    await waitFor(() => expect(logError).toHaveBeenCalled());
    expect(screen.getByText("recommended:First")).toBeTruthy();
    expect(screen.queryByText("The model catalog could not be loaded.")).toBeNull();
  });
});

describe("LandingPage installed list refresh", () => {
  it("surfaces a non-ok or a thrown refresh in the error modal, and closes it", async () => {
    routes.local = [baseLocal];
    render(<LandingPage />);
    await screen.findByTitle("Refresh your models");

    tracedFetchMock.mockImplementation(async (url, opts = {}) => {
      if (String(url).endsWith("/llms/local") && !opts.method) return { ok: false, status: 500 };
      return defaultFetch(url, opts);
    });
    fireEvent.click(screen.getByTitle("Refresh your models"));

    expect(await screen.findByText(/Error: Failed to fetch local models/)).toBeTruthy();
    fireEvent.click(screen.getByText("close-error"));
    await waitFor(() => expect(screen.queryByText(/Error:/)).toBeNull());

    // A thrown refresh lands in the same error modal.
    tracedFetchMock.mockImplementation(async (url, opts = {}) => {
      if (String(url).endsWith("/llms/local") && !opts.method) throw new Error("offline");
      return defaultFetch(url, opts);
    });
    fireEvent.click(screen.getByTitle("Refresh your models"));

    expect(await screen.findByText(/Error: Failed to fetch local models/)).toBeTruthy();
  });

  it("reloads the installed list when a download completes anywhere, and not before (#205)", async () => {
    const { rerender } = render(<LandingPage />);

    // Mount fetches the local list once; the completion effect stays inert
    // while completionCount is 0.
    await waitFor(() => expect(localCalls().length).toBeGreaterThan(0));
    expect(localCalls()).toHaveLength(1);

    // A download somewhere completes -> the context bumps completionCount.
    ctx.completionCount = 1;
    rerender(<LandingPage />);

    await waitFor(() => expect(localCalls()).toHaveLength(2));
  });

  it("reloads the installed list after a download started from a card completes", async () => {
    render(<LandingPage />);
    fireEvent.click(await screen.findByText("dl:First"));

    expect(ctx.open).toHaveBeenCalledTimes(1);
    const [model, callbacks] = ctx.open.mock.calls[0];
    expect(model.name).toBe("First");

    const before = localCalls().length;
    freezeTimers();
    const completed = callbacks.onComplete();
    await completed;
    expect(localCalls().length).toBe(before + 1);
  });

  it("keeps showing the installed list while a background reload is in flight", async () => {
    routes.local = [{ id: 1, name: "base-model", model_metadata: "{}" }];
    render(<LandingPage />);
    await screen.findByTestId("installed-models-list");

    let release;
    const gate = new Promise((resolve) => (release = resolve));
    tracedFetchMock.mockImplementation(async (url, opts = {}) => {
      if (String(url).endsWith("/llms/local") && !opts.method) await gate;
      return defaultFetch(url, opts);
    });
    fireEvent.click(screen.getByTitle("Refresh your models"));
    await waitFor(() => expect(localCalls().length).toBe(2));

    expect(screen.getByTestId("installed-models-list")).toBeTruthy();
    release();
    await waitFor(() => expect(screen.getByTestId("installed-models-list")).toBeTruthy());
  });
});

describe("LandingPage local card actions", () => {
  beforeEach(() => {
    routes.local = [baseLocal];
  });

  it("navigates to the knowledge-base attach flow and shows Unknown for broken metadata", async () => {
    routes.local = [{ ...baseLocal, model_metadata: 42 }]; // non-string -> parse fallback
    render(<LandingPage />);
    await screen.findByText("base-model");

    expect(screen.getByText("Size: Unknown")).toBeTruthy();
    fireEvent.click(screen.getByTitle("Knowledge bases"));
    expect(navigateMock).toHaveBeenCalledWith("/erudi/attach_knowledge_base?model=base-model");
    fireEvent.click(screen.getByTitle("Chat"));
    expect(navigateMock).toHaveBeenCalledWith("/erudi/chat?model=base-model");
  });

  it("shows the success modal after a confirmed delete and closes it", async () => {
    render(<LandingPage />);
    await screen.findByText("base-model");

    fireEvent.click(screen.getByTitle("Delete model"));
    const confirm = await screen.findByText("confirm-delete");
    freezeTimers();
    fireEvent.click(confirm);

    await vi.waitFor(() =>
      expect(
        screen.getByText("Success: Model base-model has been successfully deleted.")
      ).toBeTruthy()
    );
    fireEvent.click(screen.getByText("close-success"));
    expect(screen.queryByText(/Success:/)).toBeNull();
    await vi.waitFor(() => expect(localCalls().length).toBeGreaterThan(1));
  });

  it("surfaces a failed delete in the error modal", async () => {
    tracedFetchMock.mockImplementation(async (url, opts = {}) => {
      if (opts.method === "DELETE") return { ok: false, status: 500, json: async () => ({}) };
      return defaultFetch(url, opts);
    });
    render(<LandingPage />);
    await screen.findByText("base-model");

    fireEvent.click(screen.getByTitle("Delete model"));
    fireEvent.click(await screen.findByText("confirm-delete"));

    expect(await screen.findByText(/Error: Failed to delete the model/)).toBeTruthy();
  });

  it("treats a 409 with an unreadable payload as a delete failure", async () => {
    tracedFetchMock.mockImplementation(async (url, opts = {}) => {
      if (opts.method === "DELETE")
        return {
          ok: false,
          status: 409,
          json: async () => {
            throw new Error("bad json");
          },
        };
      return defaultFetch(url, opts);
    });
    render(<LandingPage />);
    await screen.findByText("base-model");

    fireEvent.click(screen.getByTitle("Delete model"));
    fireEvent.click(await screen.findByText("confirm-delete"));

    expect(await screen.findByText(/Error: Failed to delete the model/)).toBeTruthy();
  });
});

describe("LandingPage assistant re-bind (#225)", () => {
  beforeEach(() => {
    routes.local = [baseLocal, orphanAssistant];
  });

  const openPickerAndChoose = async ({ beforeChoosing = () => {} } = {}) => {
    render(<LandingPage />);
    await screen.findByText("kb-helper");
    fireEvent.click(screen.getByTitle("Re-bind to another installed model"));
    // The picker entry is a plain div; the base model's card title is an h3.
    const target = screen.getAllByText("base-model").find((el) => el.tagName !== "H3");
    beforeChoosing();
    fireEvent.click(target);
  };

  it("POSTs the new base id, shows the success modal and reloads the installed list", async () => {
    await openPickerAndChoose({ beforeChoosing: freezeTimers });

    await vi.waitFor(() =>
      expect(
        screen.getByText("Success: kb-helper now uses the weights of base-model.")
      ).toBeTruthy()
    );
    const rebindCall = tracedFetchMock.mock.calls.find(([u]) =>
      String(u).endsWith("/llms/9/rebind")
    );
    expect(rebindCall[1].method).toBe("POST");
    expect(JSON.parse(rebindCall[1].body)).toEqual({ new_base_llm_id: 5 });
    await vi.waitFor(() => expect(localCalls().length).toBeGreaterThan(1));
  });

  it("surfaces a failed re-bind in the error modal", async () => {
    tracedFetchMock.mockImplementation(async (url, opts = {}) => {
      if (String(url).endsWith("/rebind")) return { ok: false, status: 500 };
      return defaultFetch(url, opts);
    });
    await openPickerAndChoose();

    expect(await screen.findByText(/Error: Failed to re-bind the assistant/)).toBeTruthy();
  });
});
