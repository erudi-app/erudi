import { describe, it, expect } from "vitest";
import { classifyStderrLine, withoutMountNotices } from "./backendStderr.js";

// main.js writes a MISSING_DEPENDENCY hint at ERROR (a packaging defect the
// bug counter shows) and any other hint as a plain line: a healthy CPU boot
// must never land in the first group.
describe("classifyStderrLine", () => {
  it("extracts a missing-module hint", () => {
    const r = classifyStderrLine("ModuleNotFoundError: No module named 'numpy'");
    expect(r).toEqual({
      code: "MISSING_DEPENDENCY",
      message: "Missing Python module: numpy",
      fatal: false,
    });
  });

  it("classifies the GPU, MLX and database noise of a healthy boot as a diagnostic", () => {
    for (const line of [
      "WARNING: CUDA not available, using CPU",
      "pynvml.NVMLError: driver not loaded",
      "mlx.core metal unavailable",
      "INFO sqlalchemy.engine connected to database erudi",
      "psycopg: connection established",
    ]) {
      expect(classifyStderrLine(line), line).toEqual({
        code: "GPU_DIAGNOSTIC",
        message: line,
        fatal: false,
      });
    }
  });

  it("returns null for unremarkable lines", () => {
    expect(classifyStderrLine("Uvicorn running on http://127.0.0.1:8765")).toBeNull();
    expect(classifyStderrLine("")).toBeNull();
  });
});

describe("withoutMountNotices", () => {
  it("drops the sandbox's line per mounted folder, and nothing else", () => {
    const chunk = [
      "bashkit: warning: writable mount at /Users/me/Documents — scripts can modify host files",
      "bashkit: warning: failed to mount /Users/me/Music: Permission denied (os error 13)",
      "bashkit: warning: writable mount at /Users/me/Pictures — scripts can modify host files",
      "Traceback (most recent call last):",
      "",
    ].join("\n");
    expect(withoutMountNotices(chunk).trim()).toBe(
      "bashkit: warning: failed to mount /Users/me/Music: Permission denied (os error 13)\n" +
        "Traceback (most recent call last):"
    );
  });
});
