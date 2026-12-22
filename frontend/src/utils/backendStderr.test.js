import { describe, it, expect } from "vitest";
import { classifyStderrLine } from "./backendStderr.js";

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
