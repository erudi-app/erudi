// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, act } from "@testing-library/react";

// The update of an installed model (#560) in the download provider: its
// download is the widget's, then the job is followed through the move and the
// deletion, across a window reload, beside another download.

const { tracedFetchMock } = vi.hoisted(() => ({ tracedFetchMock: vi.fn() }));

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn() },
  apiClient: { get: vi.fn() },
  tracedFetch: tracedFetchMock,
}));

import { DownloadModalProvider, useDownloadModal } from "./DownloadModalContext";
import { successorIn } from "../shared/modelSuccessors";

const PREVIEW = {
  llm_id: 1,
  name: "Qwen3 4B",
  target: { llm_id: 70, name: "Qwen3.5 4B", base_repo: "Qwen/Qwen3.5-4B" },
  to_download: true,
  conversation_count: 2,
  assistant_count: 0,
};

let preview;
let keepOld;
let started;
// The job as the backend holds it; null: the backend does not answer.
let job;
let seen;

const update = (state, error_code = null) => ({
  old_llm_id: state === "done" ? null : 1,
  keep_old: keepOld,
  state,
  error_code,
});
const setJob = (status, state, extra = {}) => {
  job = { ...job, status, update: update(state, extra.error_code), ...extra };
};

function Consumer() {
  seen = useDownloadModal();
  return (
    <>
      <button onClick={() => seen.startUpdate(preview, keepOld).then(...started)}>UPDATE</button>
      <button onClick={() => seen.open({ id: 2, name: "Other" })}>OPEN</button>
    </>
  );
}

const renderProvider = () =>
  render(
    <DownloadModalProvider>
      <Consumer />
    </DownloadModalProvider>
  );

const advance = async (ms) => {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
};
const start = async () => {
  await act(async () => {
    fireEvent.click(screen.getByText("UPDATE"));
    await vi.advanceTimersByTimeAsync(0);
  });
};
const widget = () => screen.queryByTestId("download-widget");
const phaseLine = () => screen.getByRole("status").textContent;
const stages = () => seen.updates.map(({ oldId, stage }) => [oldId, stage]);
const sent = (method, end) =>
  tracedFetchMock.mock.calls.filter(
    ([url, options]) => (options?.method ?? "GET") === method && String(url).endsWith(end)
  );

beforeEach(() => {
  vi.useFakeTimers();
  localStorage.clear();
  const root = document.createElement("div");
  root.setAttribute("id", "modal-root");
  document.body.appendChild(root);
  preview = PREVIEW;
  keepOld = false;
  started = [vi.fn(), vi.fn()];
  job = { id: 5, local_model_id: 71, progress: 0, time_left: 0, total_bytes: 0 };
  setJob("pending", "pending");
  tracedFetchMock.mockReset();
  tracedFetchMock.mockImplementation(async (url, options = {}) => {
    const path = String(url);
    if (!job) throw new TypeError("Failed to fetch");
    if (path.endsWith("/llms/2/download")) {
      return { ok: true, json: async () => ({ id: 6 }) };
    }
    if (path.endsWith("/downloads/6/status")) {
      return { ok: true, json: async () => ({ id: 6, status: "running", progress: 1 }) };
    }
    if (options.method === "POST" && path.endsWith("/cancel")) {
      setJob("cancelled", "not_applied");
    }
    return { ok: true, status: 200, json: async () => ({ ...job }) };
  });
});

afterEach(() => {
  cleanup();
  document.getElementById("modal-root")?.remove();
  vi.runOnlyPendingTimers();
  vi.useRealTimers();
});

describe("a model update in the download provider", () => {
  it("downloads, moves, deletes, and says it is done", async () => {
    renderProvider();
    await start();
    expect(JSON.parse(sent("POST", "/llms/1/update")[0][1].body)).toEqual({
      target_base_repo: "Qwen/Qwen3.5-4B",
      keep_old: false,
    });
    expect(started[0]).toHaveBeenCalled();
    expect(stages()).toEqual([[1, "downloading"]]);

    setJob("running", "pending", { progress: 42 });
    await advance(2000);
    expect(seen.updates[0].progress).toBe(42);
    expect(seen.isDownloading).toBe(true);
    expect(widget().textContent).toContain("Qwen3.5 4B");
    expect(screen.getByTestId("download-widget-cancel")).toBeTruthy();

    // The job reads completed before the move: the update is not over.
    setJob("completed", "pending", { progress: 100 });
    await advance(2000);
    expect(stages()).toEqual([[1, "moving"]]);
    expect(seen.isDownloading).toBe(false);
    expect(phaseLine()).toBe("Moving your conversations…");
    expect(screen.queryByTestId("download-widget-cancel")).toBeNull();
    const installed = seen.completionCount;
    expect(installed).toBeGreaterThan(0);

    setJob("completed", "moved");
    await advance(2000);
    expect(stages()).toEqual([[1, "deleting"]]);
    expect(phaseLine()).toBe("Deleting Qwen3 4B…");
    expect(seen.completionCount).toBe(installed + 1);
    // It lasts as long as a running answer.
    await advance(10 * 60_000);
    expect(phaseLine()).toBe("Deleting Qwen3 4B…");

    setJob("completed", "done");
    await advance(2000);
    expect(phaseLine()).toBe("Update complete");
    expect(widget().textContent).toContain("Qwen3.5 4B has replaced Qwen3 4B.");
    expect(seen.completionCount).toBe(installed + 2);
    expect(successorIn([{ id: 71 }], { name: "Qwen3 4B" })).toEqual({ id: 71 });

    const polls = sent("GET", "/downloads/5/status").length;
    await advance(10_000);
    expect(seen.updates).toEqual([]);
    expect(sent("GET", "/downloads/5/status")).toHaveLength(polls);
  });

  it("says so when the old model stays, and that nothing had to move", async () => {
    keepOld = true;
    preview = { ...PREVIEW, conversation_count: 0 };
    renderProvider();
    await start();
    setJob("completed", "pending", { progress: 100 });
    await advance(4000);
    expect(phaseLine()).toBe("Finishing the update…");
    setJob("completed", "done");
    await advance(2000);
    expect(widget().textContent).toContain(
      "Qwen3.5 4B is installed. Qwen3 4B is still in your models."
    );
  });

  it("cancels like any download, and the row is free again", async () => {
    renderProvider();
    await start();
    await advance(2000);
    await act(async () => {
      fireEvent.click(screen.getByTestId("download-widget-cancel"));
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(sent("POST", "/downloads/5/cancel")).toHaveLength(1);
    expect(seen.updates).toEqual([]);
    expect(phaseLine()).toBe("Download cancelled");
    cleanup();
    renderProvider();
    await advance(4000);
    expect(widget()).toBeNull();
  });

  it.each([
    ["not_applied", "loses_images", "Update not applied", "does not read images"],
    ["moved", "delete_failed", "Update not finished", "could not be deleted"],
  ])("%s, %s: says why, until it is dismissed", async (state, error_code, label, why) => {
    renderProvider();
    await start();
    setJob("completed", state, { error_code });
    await advance(4000);
    expect(phaseLine()).toBe(label);
    expect(widget().textContent).toContain(why);
    await advance(60_000);
    expect(widget()).toBeTruthy();
    fireEvent.click(screen.getByText("Dismiss"));
    expect(seen.updates).toEqual([]);
  });

  it("goes straight to the move when the new model is already installed", async () => {
    preview = { ...PREVIEW, to_download: false };
    setJob("completed", "pending");
    renderProvider();
    await start();
    expect(stages()).toEqual([[1, "moving"]]);
    expect(seen.isDownloading).toBe(false);
  });

  it("hands a refused start to the page, with what the refusal carries", async () => {
    tracedFetchMock.mockImplementation(async () => ({
      ok: false,
      status: 409,
      text: async () =>
        JSON.stringify({ error: { type: "STATE_CONFLICT", detail: { reason: "no_update" } } }),
    }));
    started = [vi.fn(), vi.fn()];
    renderProvider();
    await start();
    expect(started[1].mock.calls[0][0].payload).toEqual({ reason: "no_update" });
    expect(seen.updates).toEqual([]);
    expect(widget()).toBeNull();
  });

  it.each([
    ["the download", "running", "pending", "downloading"],
    ["the move", "completed", "pending", "moving"],
    ["the deletion", "completed", "moved", "deleting"],
  ])("takes %s up again after a window reload", async (_, status, state, stage) => {
    renderProvider();
    await start();
    cleanup();
    setJob(status, state, { progress: 50 });
    renderProvider();
    await advance(0);
    expect(stages()).toEqual([[1, stage]]);
    expect(widget().textContent).toContain(stage === "downloading" ? "50%" : "…");
  });

  it("says after a reload why it stopped meanwhile, in the open panel", async () => {
    renderProvider();
    await start();
    cleanup();
    setJob("completed", "not_applied", { error_code: "loses_tools" });
    renderProvider();
    await advance(0);
    expect(widget().textContent).toContain("cannot use tools");
    expect(screen.getByText("Dismiss")).toBeTruthy();
  });

  it("says after a restart that the download did not finish", async () => {
    renderProvider();
    await start();
    cleanup();
    setJob("failed", "not_applied");
    job.update.error_code = null;
    job.error_code = "interrupted";
    renderProvider();
    await advance(0);
    expect(widget().textContent).toContain("interrupted because Erudi closed");
    expect(seen.updates).toEqual([]);
  });

  it("waits for a backend that does not answer", async () => {
    renderProvider();
    await start();
    setJob("completed", "moved");
    await advance(2000);
    const held = job;
    job = null;
    await advance(10_000);
    expect(stages()).toEqual([[1, "deleting"]]);
    job = held;
    setJob("completed", "done");
    await advance(2000);
    expect(phaseLine()).toBe("Update complete");
  });

  it("follows the deletion behind another download", async () => {
    renderProvider();
    await start();
    setJob("completed", "moved");
    await advance(2000);
    fireEvent.click(screen.getByText("OPEN"));
    await act(async () => {
      fireEvent.click(screen.getByTestId("confirmation-confirm"));
      await vi.advanceTimersByTimeAsync(4000);
    });
    expect(widget().textContent).toContain("Other");
    expect(stages()).toEqual([[1, "deleting"]]);
    setJob("completed", "done");
    await advance(2000);
    expect(stages()).toEqual([[1, "updated"]]);
  });
});
