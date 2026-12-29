import { describe, it, expect } from "vitest";
import { readQuit } from "./quitLog";

const line = (text) => `[2026-01-01T00:00:00.000Z] ${text}`;
const log = (...texts) => texts.map(line).join("\n");
const STOP = "Stopping backend process before quit...";

describe("readQuit", () => {
  it("reads a quit the window saw: its lines after the stop, its errors and warnings", () => {
    const quit = readQuit(
      log(
        STOP,
        "[renderer:APIClient] INFO api.request {}",
        "[renderer:APIClient] ERROR api.failure {}",
        "[renderer:Page] WARN Could not read",
        "[main] WARN not the window's",
        "Main window closed"
      )
    );
    expect(quit).toMatchObject({ stopped: true, windowClosedFirst: false, linesAfterStop: 3 });
    expect(quit.problems).toEqual([
      line("[renderer:APIClient] ERROR api.failure {}"),
      line("[renderer:Page] WARN Could not read"),
    ]);
  });

  it("leaves the next launch's lines out", () => {
    const quit = readQuit(
      log(STOP, "Starting app, log file: /x", "[renderer:APIClient] ERROR api.failure {}")
    );
    expect(quit).toMatchObject({ problems: [], linesAfterStop: 0 });
  });

  it("says the window was closed before the stop, and when no stop was logged", () => {
    expect(readQuit(log("Main window closed", STOP)).windowClosedFirst).toBe(true);
    expect(readQuit(log("[renderer:App] INFO x")).stopped).toBe(false);
  });
});
