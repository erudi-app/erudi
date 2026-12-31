import { afterEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { currentBackendUrl, readE2eEnvironment } from "./environment";

const roots = [];
afterEach(() => {
  for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true });
});

describe("currentBackendUrl", () => {
  function environmentWithAppLog(text) {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), "erudi-e2e-env-"));
    roots.push(root);
    if (text !== null) {
      fs.mkdirSync(path.join(root, "logs"));
      fs.writeFileSync(path.join(root, "logs", "erudi-backend.log"), text);
    }
    return readE2eEnvironment({ ...BASE, ERUDI_E2E_DATA_ROOT: root });
  }

  it("is the backend the app named last: a restarted backend may have moved", () => {
    const e2e = environmentWithAppLog(
      "[t] Backend reported ready on port 27182; confirming health...\n" +
        "[t] Renderer requested a backend restart.\n" +
        "[t] Backend reported ready on port 27183; confirming health...\n"
    );
    expect(currentBackendUrl(e2e)).toBe("http://127.0.0.1:27183");
  });

  it("is the launcher's backend when the app log names none", () => {
    expect(currentBackendUrl(environmentWithAppLog(null))).toBe("http://127.0.0.1:27182");
    expect(currentBackendUrl(environmentWithAppLog("[t] starting\n"))).toBe(
      "http://127.0.0.1:27182"
    );
  });
});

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

  it("reads the command of the MCP server double, word by word", () => {
    const words = ["C:\\Program Files\\python.exe", "/repo/mcp_server.py"];
    const env = { ...BASE, ERUDI_E2E_MCP_SERVER: JSON.stringify(words) };
    expect(readE2eEnvironment(env).mcpServer).toEqual(words);
    expect(readE2eEnvironment(BASE).mcpServer).toEqual([]);
  });

  it("has no control directory when the mock does not run", () => {
    expect(readE2eEnvironment(BASE).controlDir).toBeNull();
  });

  it("refuses to run outside the launcher, naming what is missing", () => {
    expect(() => readE2eEnvironment({})).toThrow(/ERUDI_E2E_CDP_PORT/);
    expect(() => readE2eEnvironment({})).toThrow(/launch_packaged_app\.py/);
    const noRoot = { ...BASE };
    delete noRoot.ERUDI_E2E_DATA_ROOT;
    expect(() => readE2eEnvironment(noRoot)).toThrow(/ERUDI_E2E_DATA_ROOT/);
  });

  it("says which launch of the group the specs run in (one of one by default)", () => {
    expect(readE2eEnvironment(BASE)).toMatchObject({ launch: 1, launches: 1 });
    expect(
      readE2eEnvironment({ ...BASE, ERUDI_E2E_LAUNCH: "2", ERUDI_E2E_LAUNCHES: "2" })
    ).toMatchObject({ launch: 2, launches: 2 });
    for (const bad of [
      { ERUDI_E2E_LAUNCH: "0", ERUDI_E2E_LAUNCHES: "2" },
      { ERUDI_E2E_LAUNCH: "3", ERUDI_E2E_LAUNCHES: "2" },
      { ERUDI_E2E_LAUNCH: "two", ERUDI_E2E_LAUNCHES: "2" },
    ]) {
      expect(() => readE2eEnvironment({ ...BASE, ...bad })).toThrow(/ERUDI_E2E_LAUNCH/);
    }
  });

  it("refuses a port that is not one", () => {
    for (const port of ["abc", "0", "65536", "12.5", "-3", " 80"]) {
      expect(() => readE2eEnvironment({ ...BASE, ERUDI_E2E_CDP_PORT: port })).toThrow(
        /ERUDI_E2E_CDP_PORT/
      );
    }
  });
});
