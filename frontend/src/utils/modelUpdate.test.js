import { describe, it, expect } from "vitest";
import {
  UPDATE_STAGE,
  UPDATE_ERROR_KEYS,
  isUpdateOver,
  updateErrorMessage,
  updateRefusalMessage,
  updateStage,
} from "./modelUpdate";

// The job of an update as GET /llms/downloads/{id}/status answers it.
const job = (status, state, error_code = null) => ({
  id: 5,
  status,
  update: { old_llm_id: 1, keep_old: false, state, error_code },
});

describe("updateStage", () => {
  it.each([
    ["pending", "pending", null, UPDATE_STAGE.DOWNLOADING],
    ["running", "pending", null, UPDATE_STAGE.DOWNLOADING],
    // The download is over before the move: the update is not.
    ["completed", "pending", null, UPDATE_STAGE.MOVING],
    ["completed", "moved", null, UPDATE_STAGE.DELETING],
    ["completed", "done", null, UPDATE_STAGE.UPDATED],
    ["completed", "not_applied", "loses_images", UPDATE_STAGE.NOT_APPLIED],
    // The conversations moved; only the old model is left.
    ["completed", "moved", "delete_failed", UPDATE_STAGE.NOT_DELETED],
    ["failed", "not_applied", null, UPDATE_STAGE.DOWNLOAD_ENDED],
    ["cancelled", "not_applied", null, UPDATE_STAGE.DOWNLOAD_ENDED],
  ])("%s, %s, %s: %s", (status, state, code, stage) => {
    expect(updateStage(job(status, state, code))).toBe(stage);
  });

  it("is over once nothing more happens by itself", () => {
    const over = Object.values(UPDATE_STAGE).filter(isUpdateOver);
    expect(over).toEqual([
      UPDATE_STAGE.UPDATED,
      UPDATE_STAGE.NOT_APPLIED,
      UPDATE_STAGE.NOT_DELETED,
      UPDATE_STAGE.DOWNLOAD_ENDED,
    ]);
  });
});

describe("what an update that stopped says", () => {
  const names = { name: "Qwen3 4B", target: "Qwen3.5 4B" };

  it("has one sentence per code, naming both models", () => {
    const sentences = Object.keys(UPDATE_ERROR_KEYS).map((code) => updateErrorMessage(code, names));
    expect(new Set(sentences).size).toBe(6);
    for (const sentence of sentences) {
      expect(sentence).toContain("Qwen3 4B");
      expect(sentence).toContain("Qwen3.5 4B");
    }
  });

  it("falls back on the retry for a code it does not know", () => {
    expect(updateErrorMessage("from_a_newer_backend", names)).toBe(
      updateErrorMessage("move_failed", names)
    );
  });
});

describe("updateRefusalMessage", () => {
  it("tells an update that can still be cancelled from one about to end", () => {
    expect(updateRefusalMessage({ reason: "updating", downloading: true }, "Qwen3 4B")).toBe(
      "Qwen3 4B is part of an update under way. Wait for it to finish, or cancel its download first."
    );
    expect(updateRefusalMessage({ reason: "updating", downloading: false }, "Qwen3 4B")).toBe(
      "The update that involves Qwen3 4B is about to finish. Try again in a moment."
    );
  });

  it("says the other refusals, and nothing for what it does not know", () => {
    expect(updateRefusalMessage({ reason: "no_update" }, "A")).toContain("no update for A");
    expect(updateRefusalMessage({ reason: "download_running" }, "A")).toContain("then update A");
    expect(updateRefusalMessage({ reason: "other" }, "A")).toBeNull();
    expect(updateRefusalMessage(null, "A")).toBeNull();
  });
});
