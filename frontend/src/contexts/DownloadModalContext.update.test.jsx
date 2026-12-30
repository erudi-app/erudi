// @vitest-environment jsdom
import React, { useEffect } from "react";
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
  assistant_count: 1,
  assistant_conversation_count: 0,
};

let preview;
let keepOld;
let started;
// The job as the backend holds it; null: the backend does not answer.
let job;
let seen;
let cancelAnswer;
let other;

const update = (state, error_code = null) => ({
  old_llm_id: state === "done" && !keepOld ? null : preview.llm_id,
  keep_old: keepOld,
  state,
  error_code,
});
const setJob = (status, state, extra = {}) => {
  job = { ...job, status, update: update(state, extra.error_code), ...extra };
};

function Consumer() {
  const modal = useDownloadModal();
  useEffect(() => {
    seen = modal;
  });
  return (
    <>
      <button onClick={() => modal.startUpdate(preview, keepOld).then(...started)}>UPDATE</button>
      <button onClick={() => modal.open({ id: 2, name: "Other" })}>OPEN</button>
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
const records = () => JSON.parse(localStorage.getItem("erudi.modelUpdates") ?? "[]");
const cancelFromWidget = () =>
  act(async () => {
    fireEvent.click(screen.getByTestId("download-widget-cancel"));
    await vi.advanceTimersByTimeAsync(0);
  });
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
  other = { id: 6, status: "running", progress: 1 };
  cancelAnswer = (path) => {
    if (path.includes("/5/")) setJob("cancelled", "not_applied");
    return { ok: true, status: 200 };
  };
  keepOld = false;
  started = [vi.fn(), vi.fn()];
  job = { id: 5, local_model_id: 71, progress: 0, time_left: 0, total_bytes: 0 };
  setJob("pending", "pending");
  tracedFetchMock.mockReset();
  tracedFetchMock.mockImplementation(async (url) => {
    const path = String(url);
    if (!job) throw new TypeError("Failed to fetch");
    if (path.endsWith("/llms/2/download")) {
      return { ok: true, json: async () => ({ id: 6 }) };
    }
    if (path.endsWith("/downloads/6/status")) return { ok: true, json: async () => other };
    if (path.endsWith("/cancel")) return cancelAnswer(path);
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
    await cancelFromWidget();
    expect(sent("POST", "/downloads/5/cancel")).toHaveLength(1);
    expect(stages()).toEqual([[1, "downloadEnded"]]);
    expect(phaseLine()).toBe("Download cancelled");
    expect(records()).toEqual([]);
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
    expect(records()).toEqual([]);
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
    // Asked again at the next of its spaced tries.
    await advance(8000);
    expect(phaseLine()).toBe("Update complete");
  });

  it("goes on after a poll of the download that failed", async () => {
    renderProvider();
    await start();
    setJob("running", "pending", { progress: 30 });
    await advance(2000);
    const held = job;
    job = null;
    await advance(2000);
    job = held;
    expect(phaseLine()).toBe("Downloading");
    expect(stages()).toEqual([[1, "downloading"]]);
    setJob("completed", "done");
    await advance(4000);
    expect(phaseLine()).toBe("Update complete");
    expect(seen.completionCount).toBeGreaterThan(0);
  });

  it("asks a silent backend less and less often, without an error each time", async () => {
    renderProvider();
    await start();
    job = null;
    await advance(2000);
    const asked = sent("GET", "/downloads/5/status").length;
    await advance(120_000);
    const tries = sent("GET", "/downloads/5/status");
    expect(tries.length - asked).toBeLessThan(12);
    expect(tries.length - asked).toBeGreaterThan(5);
    expect(tries.at(-1)[1].silentFailure).toBe(true);
  });

  it("says that the end of the download drags on, and still sees it end", async () => {
    renderProvider();
    await start();
    setJob("running", "pending", { progress: 100 });
    await advance(200_000);
    expect(widget().dataset.phase).toBe("stalled");
    expect(seen.isDownloading).toBe(false);
    fireEvent.click(screen.getByText("Dismiss"));
    await advance(1000);
    expect(widget()).toBeNull();
    expect(stages()).toEqual([[1, "downloading"]]);
    setJob("completed", "moved");
    await advance(2000);
    expect(phaseLine()).toBe("Deleting Qwen3 4B…");
  });

  it("keeps following when the cancel could not be sent, and says it", async () => {
    renderProvider();
    await start();
    setJob("running", "pending", { progress: 30 });
    await advance(2000);
    cancelAnswer = () => {
      throw new TypeError("Failed to fetch");
    };
    await cancelFromWidget();
    expect(phaseLine()).toBe("Downloading");
    expect(widget().textContent).toContain("Failed to cancel download");
    expect(records()).toHaveLength(1);
    setJob("completed", "done");
    await advance(2000);
    expect(phaseLine()).toBe("Update complete");
  });

  it("lets a download being installed finish when its cancel is refused", async () => {
    renderProvider();
    await start();
    setJob("running", "pending", { progress: 100 });
    await advance(2000);
    cancelAnswer = () => ({ ok: false, status: 409 });
    let resolved = false;
    await act(async () => {
      seen.cancelDownload().then(() => {
        resolved = true;
      });
      await vi.advanceTimersByTimeAsync(2000);
    });
    expect(seen.isCompleting).toBe(true);
    expect(resolved).toBe(false);
    setJob("completed", "pending");
    await advance(4000);
    expect(resolved).toBe(true);
    expect(seen.isCompleting).toBe(false);
    expect(stages()).toEqual([[1, "moving"]]);
  });

  it("does not announce a finished update again after a reload", async () => {
    renderProvider();
    await start();
    setJob("completed", "done");
    await advance(2000);
    expect(records()).toEqual([]);
    cleanup();
    renderProvider();
    await advance(4000);
    expect(widget()).toBeNull();
  });

  it("names no successor for a model that was kept", async () => {
    keepOld = true;
    preview = { ...PREVIEW, llm_id: 40, name: "Kept" };
    setJob("pending", "pending");
    renderProvider();
    await start();
    setJob("completed", "done");
    await advance(2000);
    expect(stages()).toEqual([[40, "updated"]]);
    expect(successorIn([{ id: 71 }], { name: "Kept" })).toBeUndefined();
  });

  it("reads the models once more after a kept update: the cards are refused just after", async () => {
    keepOld = true;
    renderProvider();
    await start();
    setJob("completed", "done");
    await advance(2000);
    const count = seen.completionCount;
    await advance(2000);
    expect(seen.completionCount).toBe(count + 1);
  });

  it.each([
    ["the job of another update", { oldId: 9 }],
    ["a record it cannot read", null],
  ])("forgets %s", async (_, record) => {
    localStorage.setItem(
      "erudi.modelUpdates",
      JSON.stringify([record && { jobId: 5, oldName: "Stale", newName: "S", ...record }])
    );
    setJob("completed", "moved");
    renderProvider();
    await advance(2000);
    expect(seen.updates).toEqual([]);
    expect(widget()).toBeNull();
  });
});

describe("a model update beside another download", () => {
  const openOther = async () => {
    await act(async () => {
      fireEvent.click(screen.getByText("OPEN"));
      await vi.advanceTimersByTimeAsync(0);
    });
  };
  const downloadOther = async () => {
    await openOther();
    await act(async () => {
      fireEvent.click(screen.getByTestId("confirmation-confirm"));
      await vi.advanceTimersByTimeAsync(4000);
    });
  };

  it("keeps its name while another download is only asked about", async () => {
    renderProvider();
    await start();
    await advance(2000);
    await openOther();
    expect(widget().textContent).toContain("Qwen3.5 4B");
    fireEvent.click(screen.getByTestId("confirmation-cancel"));
    expect(widget().textContent).not.toContain("Other");
  });

  it("stays in front, followed and cancellable, the other on its own line", async () => {
    renderProvider();
    await start();
    setJob("running", "pending", { progress: 30 });
    await advance(2000);
    await downloadOther();
    expect(stages()).toEqual([[1, "downloading"]]);
    expect(screen.getByTestId("download-widget-name").textContent).toBe("Qwen3.5 4B");
    const line = screen.getByTestId("download-widget-other");
    expect(line.textContent).toBe("OtherDownloading 1%");

    fireEvent.click(line);
    expect(screen.getByTestId("download-widget-name").textContent).toBe("Other");
    await cancelFromWidget();
    expect(sent("POST", "/downloads/6/cancel")).toHaveLength(1);
    expect(sent("POST", "/downloads/5/cancel")).toHaveLength(0);
    expect(stages()).toEqual([[1, "downloading"]]);

    setJob("completed", "not_applied", { error_code: "loses_tools" });
    await advance(2000);
    expect(widget().textContent).toContain("cannot use tools");
  });

  it("cancels both before the engine changes", async () => {
    renderProvider();
    await start();
    await advance(2000);
    await downloadOther();
    await act(async () => {
      seen.cancelDownload();
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(sent("POST", "/downloads/5/cancel")).toHaveLength(1);
    expect(sent("POST", "/downloads/6/cancel")).toHaveLength(1);
    expect(seen.isDownloading).toBe(false);
  });

  it("follows the deletion behind the download", async () => {
    renderProvider();
    await start();
    setJob("completed", "moved");
    await advance(2000);
    await downloadOther();
    expect(screen.getByTestId("download-widget-name").textContent).toBe("Other");
    expect(screen.getByTestId("download-widget-other").textContent).toContain("Deleting Qwen3 4B…");
    setJob("completed", "done");
    await advance(2000);
    expect(stages()).toEqual([[1, "updated"]]);
  });

  it("is not hidden behind a download that failed before it", async () => {
    other = { id: 6, status: "failed", progress: 1, error_code: "offline" };
    renderProvider();
    await downloadOther();
    expect(phaseLine()).toBe("Download failed");
    setJob("completed", "not_applied", { error_code: "loses_tools" });
    await start();
    expect(phaseLine()).toBe("Update not applied");
    expect(screen.queryByTestId("download-widget-other")).toBeNull();
  });
});
