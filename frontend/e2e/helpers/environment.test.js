import { describe, expect, it } from "vitest";
import path from "node:path";
import { readE2eEnvironment } from "./environment";

const BASE = {
  ERUDI_E2E_CDP_PORT: "41234",
  ERUDI_E2E_BACKEND_PORT: "27182",
  ERUDI_E2E_DATA_ROOT: path.join("/tmp", "erudi-e2e-root"),
};

describe("readE2eEnvironment", () => {
  it("resolves the endpoints and the files of the app the launcher started", () => {
    const control = path.join(BASE.ERUDI_E2E_DATA_ROOT, "mock-control");
    const env = readE2eEnvironment({ ...BASE, ERUDI_MOCK_CONTROL_DIR: control });
    expect(env.cdpUrl).toBe("http://127.0.0.1:41234");
    expect(env.backendUrl).toBe("http://127.0.0.1:27182");
    expect(env.dataRoot).toBe(BASE.ERUDI_E2E_DATA_ROOT);
    expect(env.backendLog).toBe(path.join(BASE.ERUDI_E2E_DATA_ROOT, "logs", "backend.log"));
    expect(env.appLog).toBe(path.join(BASE.ERUDI_E2E_DATA_ROOT, "logs", "erudi-backend.log"));
    expect(env.controlDir).toBe(control);
    expect(env.allowedErrorsFile).toBe(
      path.join(BASE.ERUDI_E2E_DATA_ROOT, "e2e-allowed-backend-errors.ndjson")
    );
    expect(env.summaryFile).toBeNull();
    expect(readE2eEnvironment({ ...BASE, ERUDI_E2E_SUMMARY_FILE: "/s.md" }).summaryFile).toBe(
      "/s.md"
    );
  });

  it("has no control directory when the mock does not run", () => {
    expect(readE2eEnvironment(BASE).controlDir).toBeNull();
  });

  it("knows the Hugging Face mock the app was pointed at", () => {
    const url = "http://127.0.0.1:50123";
    expect(readE2eEnvironment({ ...BASE, HF_ENDPOINT: url }).hfEndpoint).toBe(url);
    expect(readE2eEnvironment(BASE).hfEndpoint).toBeNull();
  });

  it("refuses to run outside the launcher, naming what is missing", () => {
    expect(() => readE2eEnvironment({})).toThrow(/ERUDI_E2E_CDP_PORT/);
    expect(() => readE2eEnvironment({})).toThrow(/launch_packaged_app\.py/);
    const noRoot = { ...BASE };
    delete noRoot.ERUDI_E2E_DATA_ROOT;
    expect(() => readE2eEnvironment(noRoot)).toThrow(/ERUDI_E2E_DATA_ROOT/);
  });

  it("refuses a port that is not one", () => {
    for (const port of ["abc", "0", "65536", "12.5", "-3", " 80"]) {
      expect(() => readE2eEnvironment({ ...BASE, ERUDI_E2E_CDP_PORT: port })).toThrow(
        /ERUDI_E2E_CDP_PORT/
      );
    }
  });
});
