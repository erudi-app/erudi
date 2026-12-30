// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, within } from "@testing-library/react";

// Updating an installed model from its row (#560): the question from the
// preview, the start, every refusal, and what the row says meanwhile. The
// download provider's part is DownloadModalContext.update.test.jsx's.

const { ctx, tracedFetchMock } = vi.hoisted(() => ({
  ctx: { open: () => {}, completionCount: 0 },
  tracedFetchMock: vi.fn(),
}));

vi.mock("../contexts/DownloadModalContext", () => ({ useDownloadModal: () => ({ ...ctx }) }));
vi.mock("../services/api/client", () => ({
  default: { get: vi.fn(async () => ({})) },
  apiClient: { get: vi.fn(async () => ({})) },
  tracedFetch: tracedFetchMock,
}));
vi.mock("react-router-dom", () => ({ useNavigate: () => vi.fn() }));
vi.mock("../components/MachineReadout", () => ({ default: () => null }));
vi.mock("../components/HuggingFaceSearchPanel", () => ({ default: () => null }));

import LandingPage from "./LandingPage.jsx";

const target = { llm_id: 70, name: "Qwen3.5 4B", base_repo: "Qwen/Qwen3.5-4B" };
const local = [
  { id: 1, name: "Qwen3 4B", link: "/m/1", update: { state: "available", target } },
  { id: 2, name: "Gemma 3", link: "/m/2", update: { state: "up_to_date" } },
];
const PREVIEW = {
  llm_id: 1,
  name: "Qwen3 4B",
  target: { ...target, release_date: null, artifact_size_bytes: 2.6e9 },
  to_download: true,
  size_difference_bytes: null,
  conversation_count: 0,
  assistant_count: 0,
  assistant_conversation_count: 0,
  disk_free_bytes: 9e9,
  disk_required_bytes: 3.7e9,
  enough_disk: true,
};
const ok = (payload) => ({ ok: true, status: 200, json: async () => payload });
const conflict = (detail) => ({
  ok: false,
  status: 409,
  json: async () => ({ error: { type: "STATE_CONFLICT", message: "no", detail } }),
  text: async () => JSON.stringify({ error: { type: "STATE_CONFLICT", message: "no", detail } }),
});

// The answer of each non-list request: "GET /llms/1/update" -> response.
let answers;
let installed;
const calls = (path) =>
  tracedFetchMock.mock.calls.filter(([url]) => String(url).endsWith(path)).length;

const row = async (name = "Qwen3 4B") => {
  const heading = await screen.findByRole("heading", { name });
  return within(heading.closest('[data-testid="installed-model-row"]'));
};
const clickUpdate = async () => {
  render(<LandingPage />);
  fireEvent.click((await row()).getByRole("button", { name: "Update: Qwen3 4B" }));
};
const message = () => screen.findByText((text) => text.length > 0, { selector: "[role=alert]" });

beforeEach(() => {
  installed = local;
  answers = { "GET /llms/1/update": ok(PREVIEW) };
  Object.assign(ctx, {
    completionCount: 0,
    isDownloading: false,
    updates: [],
    startUpdate: vi.fn(async () => {}),
  });
  tracedFetchMock.mockReset();
  tracedFetchMock.mockImplementation(async (url, options = {}) => {
    const path = String(url).replace(/^.*\/erudi/, "");
    if (path === "/llms/local") return ok(installed);
    if (path === "/hardware/detailed") return ok({});
    return answers[`${options.method ?? "GET"} ${path}`] ?? ok([]);
  });
});
afterEach(cleanup);

const refuse = (payload) =>
  Object.assign(new Error("refused"), { status: 409, reason: payload.reason, payload });

describe("LandingPage update of an installed model", () => {
  it("asks from the preview, then starts with what was confirmed", async () => {
    await clickUpdate();
    const dialog = within(await screen.findByTestId("update-dialog"));
    expect(ctx.startUpdate).not.toHaveBeenCalled();
    fireEvent.click(dialog.getByRole("switch"));
    fireEvent.click(dialog.getByTestId("update-confirm"));
    await waitFor(() => expect(screen.queryByTestId("update-dialog")).toBeNull());
    expect(ctx.startUpdate).toHaveBeenCalledWith(PREVIEW, true);
    expect((await row("Gemma 3")).queryByRole("button", { name: /^Update/ })).toBeNull();
  });

  it("waits while another model downloads, and says why", async () => {
    ctx.isDownloading = true;
    render(<LandingPage />);
    const button = (await row()).getByRole("button", { name: /^Update: Qwen3 4B/ });
    expect(button.disabled).toBe(true);
    expect((await row()).getByText(/Another model is being downloaded/)).toBeTruthy();
  });

  it.each([
    [{ reason: "updating", downloading: true }, /cancel its download first/],
    [{ reason: "updating", downloading: false }, /about to finish/],
    [{ reason: "no_update" }, /no update for Qwen3 4B any more/],
  ])("says why there is no question to ask: %j", async (detail, sentence) => {
    answers["GET /llms/1/update"] = conflict(detail);
    await clickUpdate();
    expect(await screen.findByText(sentence)).toBeTruthy();
    expect(screen.queryByTestId("update-dialog")).toBeNull();
    // The row's offer was out of date.
    await waitFor(() => expect(calls("/llms/local")).toBe(2));
  });

  it("asks again with the new facts when the release changed", async () => {
    const newer = { ...PREVIEW, target: { ...PREVIEW.target, name: "Qwen4 4B" } };
    ctx.startUpdate.mockRejectedValueOnce(refuse({ reason: "target_changed", preview: newer }));
    await clickUpdate();
    fireEvent.click(await screen.findByTestId("update-confirm"));
    expect((await message()).textContent).toContain("has changed in the meantime");
    expect(screen.getByTestId("update-facts").textContent).toContain("Qwen4 4B");
    fireEvent.click(screen.getByTestId("update-confirm"));
    await waitFor(() => expect(ctx.startUpdate).toHaveBeenLastCalledWith(newer, false));
  });

  it("says in the question that the disk filled up meanwhile", async () => {
    ctx.startUpdate.mockRejectedValueOnce(
      refuse({ reason: "disk_full", disk_free_bytes: 1.2e9, disk_required_bytes: 3.7e9 })
    );
    await clickUpdate();
    fireEvent.click(await screen.findByTestId("update-confirm"));
    expect((await message()).textContent).toContain("1.2 GB is free");
    expect(screen.queryByTestId("update-confirm")).toBeNull();
  });

  it.each([
    [refuse({ reason: "download_running" }), /then update Qwen3 4B/],
    [new TypeError("Failed to fetch"), /Qwen3 4B could not be updated: /],
  ])("closes the question on any other refusal: %s", async (error, sentence) => {
    ctx.startUpdate.mockRejectedValueOnce(error);
    await clickUpdate();
    fireEvent.click(await screen.findByTestId("update-confirm"));
    expect(await screen.findByText(sentence)).toBeTruthy();
    expect(screen.queryByTestId("update-dialog")).toBeNull();
  });

  it.each([
    [{ stage: null }, "Updating…"],
    [{ stage: "downloading", progress: 42.4 }, "Updating… 42%"],
    [{ stage: "moving", moves: true }, "Moving your conversations…"],
    [{ stage: "moving", moves: false }, "Finishing the update…"],
    [{ stage: "deleting" }, "Deleting Qwen3 4B…"],
  ])("the row says what is happening: %j", async (update, sentence) => {
    ctx.updates = [{ jobId: 5, oldId: 1, oldName: "Qwen3 4B", ...update }];
    render(<LandingPage />);
    const updating = await row();
    expect(updating.getByTestId("installed-model-updating").textContent).toBe(sentence);
    expect(updating.queryByRole("button", { name: /^Update/ })).toBeNull();
  });

  it("offers the update again once it is over", async () => {
    ctx.updates = [{ jobId: 5, oldId: 1, oldName: "Qwen3 4B", stage: "notApplied" }];
    render(<LandingPage />);
    expect((await row()).getByRole("button", { name: /^Update/ })).toBeTruthy();
  });

  it("says why an assistant is not re-bound to a model of an update under way", async () => {
    installed = [...local, { id: 3, name: "Notes", kb_id: 8, weights_available: false }];
    answers["POST /llms/3/rebind"] = conflict({ reason: "updating", downloading: false });
    render(<LandingPage />);
    fireEvent.click((await row("Notes")).getByRole("button", { name: "Re-bind" }));
    fireEvent.click(await screen.findByRole("button", { name: "Qwen3 4B" }));
    expect(await screen.findByText(/involves Qwen3 4B is about to finish/)).toBeTruthy();
  });

  it("says why a model of an update under way is not deleted", async () => {
    answers["DELETE /llms/1"] = conflict({ reason: "updating", downloading: true });
    render(<LandingPage />);
    fireEvent.click((await row()).getByRole("button", { name: "Delete model: Qwen3 4B" }));
    fireEvent.click(await screen.findByRole("button", { name: "Delete" }));
    expect(await screen.findByText(/cancel its download first/)).toBeTruthy();
  });
});
