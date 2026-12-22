// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

// #228 sibling contract for models: deleting a model must fire exactly ONE
// DELETE request, and a failed DELETE must surface an error message to the
// user instead of failing silently. The trash buttons carry an aria-label
// (#766).
//
// Guarded base delete from the rail (#317): during QA the rail sent a bare
// DELETE, the backend answered 409 (base with dependent KB assistants) and the
// guard flow was unreachable — the model silently stayed in the list. The rail
// must run the same guarded flow as the installed cards: dependents pre-check,
// guard dialog with "Delete anyway" retrying with ?orphan_dependents=true, and
// the 409 payload as safety net.

const { tracedFetchMock, openDownloadMock } = vi.hoisted(() => ({
  tracedFetchMock: vi.fn(),
  openDownloadMock: vi.fn(),
}));

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn(async () => []) },
  apiClient: { get: vi.fn(async () => []) },
  tracedFetch: tracedFetchMock,
}));

vi.mock("../contexts/DownloadModalContext", () => ({
  useDownloadModal: () => ({ open: openDownloadMock, completionCount: 0 }),
}));

import ModelCollapsibleSection from "./ModelCollapsibleSection.jsx";

const localModels = [
  { id: 1, name: "gemma-270m" },
  { id: 2, name: "qwen-0.5b" },
];
const remoteModels = [
  { id: 10, name: "llama-3-8b", runnable: true },
  { id: 11, name: "mixtral-8x7b", runnable: false },
];

const listResponse = (models) => ({ ok: true, json: async () => models });

const deleteCalls = () =>
  tracedFetchMock.mock.calls.filter(([, opts]) => opts?.method === "DELETE");

// The list must settle as soon as the fetch does: setTimeout is frozen and never
// advanced, so a fixed wait between the fetch and the rows would keep the
// spinner up and fail the test. The real clock comes back afterwards because
// RTL's waitFor and findBy* wait on a setTimeout of their own.
const finishLoading = async () => {
  await act(async () => {});
  vi.useRealTimers();
};

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  tracedFetchMock.mockReset();
  openDownloadMock.mockReset();
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe("ModelCollapsibleSection fetch & render", () => {
  it("fetches /llms/local for Local Models and renders the rows after loading", async () => {
    tracedFetchMock.mockImplementation(async () => listResponse(localModels));
    render(<ModelCollapsibleSection kind="local" />);

    expect(screen.getByText("Loading models...")).toBeDefined();
    await finishLoading();
    expect(screen.getByText("gemma-270m")).toBeDefined();
    expect(screen.getByText("qwen-0.5b")).toBeDefined();
    expect(String(tracedFetchMock.mock.calls[0][0])).toContain("/llms/local");
  });

  it("fetches /llms/remote for Remote Models and marks non-runnable rows unavailable", async () => {
    tracedFetchMock.mockImplementation(async () => listResponse(remoteModels));
    render(<ModelCollapsibleSection kind="remote" />);

    await finishLoading();
    expect(screen.getByText("llama-3-8b")).toBeDefined();
    expect(String(tracedFetchMock.mock.calls[0][0])).toContain("/llms/remote");
    expect(screen.getByText("unavailable")).toBeDefined();
    expect(screen.getByTitle("Unavailable on your hardware")).toBeDefined();
  });

  it("shows the empty-state copy per section when the list is empty", async () => {
    tracedFetchMock.mockImplementation(async () => listResponse([]));
    render(<ModelCollapsibleSection kind="local" />);
    await finishLoading();
    expect(screen.getByText("No models here...")).toBeDefined();
    cleanup();

    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    tracedFetchMock.mockClear();
    tracedFetchMock.mockImplementation(async () => listResponse([]));
    render(<ModelCollapsibleSection kind="remote" />);
    await finishLoading();
    expect(screen.getByText("No models available...")).toBeDefined();
  });

  it("surfaces an error message when the initial fetch rejects", async () => {
    tracedFetchMock.mockImplementation(async () => {
      throw new Error("network down");
    });
    render(<ModelCollapsibleSection kind="local" />);
    await finishLoading();

    await waitFor(() => expect(screen.getByText(/Failed to fetch available models/)).toBeDefined());
    // Closing the error modal clears the message.
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(screen.queryByText(/Failed to fetch available models/)).toBeNull();
  });

  it("re-fetches local models when the refresh icon is clicked", async () => {
    tracedFetchMock.mockImplementation(async () => listResponse(localModels));
    render(<ModelCollapsibleSection kind="local" />);
    await finishLoading();
    expect(screen.getByText("gemma-270m")).toBeDefined();

    tracedFetchMock.mockClear();
    fireEvent.click(screen.getByRole("button", { name: "Refresh installed models" }));
    await waitFor(() => expect(tracedFetchMock).toHaveBeenCalledTimes(1));
    expect(String(tracedFetchMock.mock.calls[0][0])).toContain("/llms/local");
  });

  it("exposes the refresh control as a named button reachable with Tab and Enter", async () => {
    tracedFetchMock.mockImplementation(async () => listResponse(localModels));
    const user = userEvent.setup();
    render(<ModelCollapsibleSection kind="local" />);
    await finishLoading();

    const refresh = screen.getByRole("button", { name: "Refresh installed models" });
    expect(refresh.getAttribute("type")).toBe("button");
    tracedFetchMock.mockClear();
    refresh.focus();
    expect(document.activeElement).toBe(refresh);
    await user.keyboard("{Enter}");
    await waitFor(() => expect(tracedFetchMock).toHaveBeenCalledTimes(1));
    expect(String(tracedFetchMock.mock.calls[0][0])).toContain("/llms/local");
  });

  it("keeps the rows on screen while a refresh is in flight", async () => {
    tracedFetchMock.mockImplementation(async () => listResponse(localModels));
    render(<ModelCollapsibleSection kind="local" />);
    await finishLoading();

    let release;
    const gate = new Promise((resolve) => (release = resolve));
    tracedFetchMock.mockClear();
    tracedFetchMock.mockImplementation(async () => {
      await gate;
      return listResponse(localModels);
    });
    fireEvent.click(screen.getByRole("button", { name: "Refresh installed models" }));
    await waitFor(() => expect(tracedFetchMock).toHaveBeenCalledTimes(1));

    expect(screen.queryByText("Loading models...")).toBeNull();
    expect(screen.getByText("gemma-270m")).toBeDefined();
    release();
    await waitFor(() => expect(screen.getByText("gemma-270m")).toBeDefined());
  });

  it("shows an error when the refresh returns a non-ok response", async () => {
    tracedFetchMock.mockImplementationOnce(async () => listResponse(localModels));
    render(<ModelCollapsibleSection kind="local" />);
    await finishLoading();
    expect(screen.getByText("gemma-270m")).toBeDefined();

    tracedFetchMock.mockImplementation(async () => ({ ok: false, status: 500 }));
    fireEvent.click(screen.getByRole("button", { name: "Refresh installed models" }));
    await waitFor(() => expect(screen.getByText(/Failed to fetch local models/)).toBeDefined());
  });

  it("collapses and expands the section when the header is clicked", async () => {
    tracedFetchMock.mockImplementation(async () => listResponse(localModels));
    const { container } = render(<ModelCollapsibleSection kind="local" />);
    await finishLoading();
    expect(screen.getByText("gemma-270m")).toBeDefined();

    const contentGrid = () => container.querySelector("div.grid");
    expect(contentGrid().className).toContain("grid-rows-[1fr]");
    fireEvent.click(screen.getByText("Local Models"));
    expect(contentGrid().className).toContain("grid-rows-[0fr]");
    fireEvent.click(screen.getByText("Local Models"));
    expect(contentGrid().className).toContain("grid-rows-[1fr]");
  });
});

describe("ModelCollapsibleSection search", () => {
  it("filters remote models by the search term and shows a not-found state", async () => {
    tracedFetchMock.mockImplementation(async () => listResponse(remoteModels));
    render(<ModelCollapsibleSection kind="remote" hasSearch />);
    await finishLoading();
    expect(screen.getByText("llama-3-8b")).toBeDefined();

    const input = screen.getByPlaceholderText("Looking for a model?");
    fireEvent.change(input, { target: { value: "LLAMA" } });
    expect(screen.getByText("llama-3-8b")).toBeDefined();
    expect(screen.queryByText("mixtral-8x7b")).toBeNull();

    fireEvent.change(input, { target: { value: "no-such-model" } });
    expect(screen.getByText("No models found...")).toBeDefined();
  });
});

describe("ModelCollapsibleSection download flow", () => {
  it("opens the download modal for a runnable remote model, not for a disabled one", async () => {
    tracedFetchMock.mockImplementation(async () => listResponse(remoteModels));
    render(<ModelCollapsibleSection kind="remote" />);
    await finishLoading();
    expect(screen.getByText("llama-3-8b")).toBeDefined();

    fireEvent.click(screen.getByText("mixtral-8x7b"));
    expect(openDownloadMock).not.toHaveBeenCalled();

    fireEvent.click(screen.getByText("llama-3-8b"));
    expect(openDownloadMock).toHaveBeenCalledTimes(1);
    expect(openDownloadMock.mock.calls[0][0]).toEqual(remoteModels[0]);
  });

  it("refreshes local models on download completion and surfaces download errors", async () => {
    tracedFetchMock.mockImplementation(async () => listResponse(remoteModels));
    const onLocalModelRefresh = vi.fn();
    render(<ModelCollapsibleSection kind="remote" onLocalModelRefresh={onLocalModelRefresh} />);
    await finishLoading();
    expect(screen.getByText("llama-3-8b")).toBeDefined();

    fireEvent.click(screen.getByText("llama-3-8b"));
    const { onComplete } = openDownloadMock.mock.calls[0][1];

    onComplete();
    expect(onLocalModelRefresh).toHaveBeenCalledTimes(1);

    // No onError: a failed or cancelled download is the widget's to report
    // (#292), so the rail must not raise a second dialog for it.
    expect(openDownloadMock.mock.calls[0][1].onError).toBeUndefined();
  });
});

describe("ModelCollapsibleSection delete (#228)", () => {
  it("fires exactly one DELETE on confirm, shows success, and refreshes the parent", async () => {
    tracedFetchMock.mockImplementation(async (url, opts) => {
      if (opts?.method === "DELETE") {
        return { ok: true };
      }
      return listResponse(localModels);
    });
    const onLocalModelRefresh = vi.fn();
    render(<ModelCollapsibleSection kind="local" onLocalModelRefresh={onLocalModelRefresh} />);
    await finishLoading();
    expect(screen.getByText("gemma-270m")).toBeDefined();

    const trash = screen.getAllByTitle("Delete model")[0];
    expect(trash.getAttribute("aria-label")).toBe("Delete model");
    fireEvent.click(trash);
    // The dialog opens once the dependents pre-check resolves (#317).
    fireEvent.click(await screen.findByRole("button", { name: "Delete" }));

    await waitFor(() =>
      expect(screen.getByText("Model gemma-270m has been successfully deleted.")).toBeDefined()
    );
    expect(deleteCalls()).toHaveLength(1);
    expect(String(deleteCalls()[0][0])).toContain("/llms/1");
    await waitFor(() => expect(onLocalModelRefresh).toHaveBeenCalledTimes(1));
  });

  it("cancelling the confirm dialog fires no DELETE", async () => {
    tracedFetchMock.mockImplementation(async () => listResponse(localModels));
    render(<ModelCollapsibleSection kind="local" />);
    await finishLoading();
    expect(screen.getByText("gemma-270m")).toBeDefined();

    fireEvent.click(screen.getAllByTitle("Delete model")[0]);
    fireEvent.click(await screen.findByRole("button", { name: "Cancel" }));

    expect(deleteCalls()).toHaveLength(0);
    // AnimatePresence keeps the dialog mounted during its exit animation.
    await waitFor(() => expect(screen.queryByText("Delete Model")).toBeNull());
  });

  it("surfaces an errorMessage when the DELETE fails", async () => {
    tracedFetchMock.mockImplementation(async (url, opts) => {
      if (opts?.method === "DELETE") {
        return { ok: false, status: 500 };
      }
      return listResponse(localModels);
    });
    render(<ModelCollapsibleSection kind="local" />);
    await finishLoading();
    expect(screen.getByText("gemma-270m")).toBeDefined();

    fireEvent.click(screen.getAllByTitle("Delete model")[0]);
    fireEvent.click(await screen.findByRole("button", { name: "Delete" }));

    await waitFor(() => expect(screen.getByText(/Failed to delete the model/)).toBeDefined());
    expect(deleteCalls()).toHaveLength(1);
    expect(screen.queryByText(/successfully deleted/)).toBeNull();
  });
});

const base = { id: 319, name: "Qwen3 4B", link: "/models/319" };
const assistant = {
  id: 320,
  name: "Nimbus Assistant",
  link: "/models/319",
  kb_id: 1,
  is_attached_to_kb: true,
};

const dependents = {
  assistants: [{ id: 320, name: "Nimbus Assistant", kb_id: 1, conversation_count: 1 }],
  own_conversation_count: 1,
  total_conversation_count: 2,
};

const jsonResponse = (payload) => ({ ok: true, status: 200, json: async () => payload });

const dependentsCalls = () =>
  tracedFetchMock.mock.calls.filter(([u]) => String(u).includes("/dependents"));

const renderRail = async (rows) => {
  render(<ModelCollapsibleSection kind="local" />);
  await finishLoading();
  expect(screen.getByText(rows[0].name)).toBeDefined();
};

describe("ModelCollapsibleSection guarded base delete (#317)", () => {
  it("pre-checks dependents and deletes with ?orphan_dependents=true from the guard dialog", async () => {
    tracedFetchMock.mockImplementation(async (url, opts = {}) => {
      const u = String(url);
      if (opts.method === "DELETE") return jsonResponse({});
      if (u.endsWith("/llms/319/dependents")) return jsonResponse(dependents);
      if (u.endsWith("/llms/local")) return jsonResponse([base]);
      return jsonResponse([]);
    });
    await renderRail([base]);

    fireEvent.click(screen.getByTitle("Delete model"));

    // The guard dialog spells out the consequences before anything is deleted.
    expect(await screen.findByText("1 assistant")).toBeTruthy();
    expect(screen.getByText(/Nimbus Assistant/)).toBeTruthy();
    expect(screen.getByText("2 conversations")).toBeTruthy();
    expect(deleteCalls()).toHaveLength(0);

    fireEvent.click(screen.getByText("Delete anyway"));

    await waitFor(() => expect(deleteCalls()).toHaveLength(1));
    expect(String(deleteCalls()[0][0])).toContain("/llms/319?orphan_dependents=true");
  });

  it("reopens the dialog with the 409 payload when the pre-check missed the dependents", async () => {
    const deleteResponses = [
      {
        ok: false,
        status: 409,
        json: async () => ({
          success: false,
          error: { type: "STATE_CONFLICT", message: "guarded", detail: dependents },
        }),
      },
      jsonResponse({}),
    ];
    tracedFetchMock.mockImplementation(async (url, opts = {}) => {
      const u = String(url);
      if (opts.method === "DELETE") return deleteResponses.shift();
      if (u.endsWith("/llms/319/dependents")) throw new Error("pre-check down");
      if (u.endsWith("/llms/local")) return jsonResponse([base]);
      return jsonResponse([]);
    });
    await renderRail([base]);

    fireEvent.click(screen.getByTitle("Delete model"));
    expect(await screen.findByText(/Are you sure you want to delete the model/)).toBeTruthy();
    fireEvent.click(screen.getByText("Delete"));

    // The 409 payload reopens the dialog as the guard — never a silent no-op.
    expect(await screen.findByText("Delete anyway")).toBeTruthy();
    expect(screen.getByText(/Nimbus Assistant/)).toBeTruthy();

    fireEvent.click(screen.getByText("Delete anyway"));
    await waitFor(() => expect(deleteCalls()).toHaveLength(2));
    expect(String(deleteCalls()[1][0])).toContain("/llms/319?orphan_dependents=true");
  });

  it("gives KB assistants the plain confirm without any dependents pre-check", async () => {
    tracedFetchMock.mockImplementation(async (url, opts = {}) => {
      const u = String(url);
      if (opts.method === "DELETE") return jsonResponse({});
      if (u.endsWith("/llms/local")) return jsonResponse([base, assistant]);
      return jsonResponse([]);
    });
    await renderRail([base, assistant]);

    const buttons = screen.getAllByTitle("Delete model");
    fireEvent.click(buttons[1]); // the assistant row

    expect(await screen.findByText(/Are you sure you want to delete the model/)).toBeTruthy();
    expect(screen.queryByText("Delete anyway")).toBeNull();
    expect(dependentsCalls()).toHaveLength(0);

    fireEvent.click(screen.getByText("Delete"));
    await waitFor(() => expect(deleteCalls()).toHaveLength(1));
    const url = String(deleteCalls()[0][0]);
    expect(url.endsWith("/llms/320")).toBe(true);
    expect(url).not.toContain("orphan_dependents");
  });

  it("surfaces an unexpected 409 without a usable payload as an error, never silence", async () => {
    tracedFetchMock.mockImplementation(async (url, opts = {}) => {
      const u = String(url);
      if (opts.method === "DELETE")
        return { ok: false, status: 409, json: async () => ({ detail: "downloading" }) };
      if (u.endsWith("/llms/319/dependents"))
        return jsonResponse({
          assistants: [],
          own_conversation_count: 0,
          total_conversation_count: 0,
        });
      if (u.endsWith("/llms/local")) return jsonResponse([base]);
      return jsonResponse([]);
    });
    await renderRail([base]);

    fireEvent.click(screen.getByTitle("Delete model"));
    expect(await screen.findByText(/Are you sure you want to delete the model/)).toBeTruthy();
    fireEvent.click(screen.getByText("Delete"));

    expect(await screen.findByText(/Failed to delete the model/)).toBeTruthy();
  });
});
