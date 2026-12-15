import { describe, it, expect } from "vitest";
import en from "../locales/en/errors.json";
import { describeBackendError } from "./backendStatus";

// Each code's own subtree, written out here rather than read from the module:
// a code mapped to another code's copy, or left to the generic one, must fail.
const CODES = [
  ["DATA_DIR_IN_USE", "dataDirInUse"],
  ["PORT_IN_USE", "portInUse"],
  ["NO_PORT_AVAILABLE", "noPortAvailable"],
  ["PORT_TIMEOUT", "portTimeout"],
  ["CRASH_BEFORE_READY", "crashBeforeReady"],
  ["IMPORT_ERROR", "importError"],
  ["DATA_PREP_ERROR", "dataPrepError"],
  ["DATABASE_ERROR", "databaseError"],
  ["CUDA_RUNTIME_ERROR", "cudaRuntimeError"],
  ["MISSING_DEPENDENCY", "missingDependency"],
  ["BACKEND_NOT_FOUND", "backendNotFound"],
  ["BACKEND_STARTUP_FAILED", "backendStartupFailed"],
  ["BACKEND_EXIT_ERROR", "backendExitError"],
  ["BACKEND_SPAWN_FAILED", "backendSpawnFailed"],
  ["UNEXPECTED_ERROR", "unexpectedError"],
  ["POLLING_ERROR", "pollingError"],
  ["BACKEND_UNREACHABLE", "backendUnreachable"],
];

describe("describeBackendError", () => {
  it("says each known code in its own words", () => {
    for (const [code, key] of CODES) {
      const { title, detail, hint } = en.backend.codes[key];
      expect(describeBackendError({ event: "startup_error", code }), code).toEqual({
        code,
        title,
        detail,
        hint,
        raw: null,
      });
      // Some codes share a line with the generic copy, never all three.
      expect({ title, detail, hint }, code).not.toEqual(en.backend.codes.unknown);
    }
  });

  it("falls back to a generic descriptor for an unknown code", () => {
    const d = describeBackendError({ event: "startup_error", code: "WAT_IS_THIS" });
    expect(d.code).toBe("WAT_IS_THIS");
    expect(d.title).toBe(en.backend.codes.unknown.title);
    expect(d.detail).toBe(en.backend.codes.unknown.detail);
    expect(d.hint).toBe(en.backend.codes.unknown.hint);
  });

  it("carries the raw backend message through when present", () => {
    const d = describeBackendError({ code: "IMPORT_ERROR", message: "No module named 'foo'" });
    expect(d.raw).toBe("No module named 'foo'");
  });

  it("tolerates a missing/blank message and a null/undefined event", () => {
    expect(describeBackendError({ code: "PORT_IN_USE" }).raw).toBeNull();
    expect(describeBackendError({ code: "PORT_IN_USE", message: "   " }).raw).toBeNull();
    expect(describeBackendError(null).title).toBeTruthy();
    expect(describeBackendError(undefined).code).toBe("UNKNOWN");
  });
});
