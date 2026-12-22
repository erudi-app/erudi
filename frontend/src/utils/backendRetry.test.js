import { describe, it, expect } from "vitest";
import {
  classifyStartupError,
  DATA_DIR_RETRY_MS,
  DATA_DIR_WAIT_MS,
  shouldWaitForDataDir,
} from "./backendRetry.js";

// The respawn decisions as the supervisor takes them are in
// backendSupervisor.test.js; what is left here is what it cannot show.

describe("classifyStartupError", () => {
  it("marks the port-contention codes transient and every other code deterministic", () => {
    expect(classifyStartupError("NO_PORT_AVAILABLE")).toBe("transient");
    expect(classifyStartupError("PORT_TIMEOUT")).toBe("transient");
    // A data folder held by the previous backend has its own, longer wait:
    // it is not one of the two quick respawns.
    for (const code of [
      "DATA_DIR_IN_USE",
      "IMPORT_ERROR",
      "DATA_PREP_ERROR",
      "CRASH_BEFORE_READY",
      "POLLING_ERROR",
      "UNKNOWN",
    ]) {
      expect(classifyStartupError(code), code).toBe("deterministic");
    }
  });
});

describe("shouldWaitForDataDir", () => {
  it("keeps respawning every 2 s for about 30 s while the previous backend holds the folder", () => {
    // The previous backend can take ~20 s to exit (uvicorn's drain, the
    // download wait, its own stops).
    expect(DATA_DIR_WAIT_MS).toBe(30000);
    expect(DATA_DIR_RETRY_MS).toBe(2000);
    expect(shouldWaitForDataDir("DATA_DIR_IN_USE", 29999)).toBe(true);
    expect(shouldWaitForDataDir("DATA_DIR_IN_USE", 30000)).toBe(false);
  });
});
