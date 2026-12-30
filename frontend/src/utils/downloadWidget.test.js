import { describe, it, expect } from "vitest";
import { widgetOrder } from "./downloadWidget";

const order = (...items) => widgetOrder(items).map((item) => item.id);

describe("widgetOrder", () => {
  it("puts what stopped first, then the downloads, the last steps, and what is done", () => {
    expect(
      order(
        { id: "done", phase: "completed" },
        { id: "deleting", phase: "updating" },
        { id: "download", phase: "finalizing" },
        { id: "failed", phase: "failed", stoppedAt: 1 }
      )
    ).toEqual(["failed", "download", "deleting", "done"]);
  });

  it("puts the latest stop first, and the first started download", () => {
    expect(
      order(
        { id: "early", phase: "failed", stoppedAt: 1 },
        { id: "first", phase: "downloading" },
        { id: "late", phase: "stalled", stoppedAt: 2 },
        { id: "second", phase: "queued" }
      )
    ).toEqual(["late", "early", "first", "second"]);
  });
});
