/**
 * The app log sits in Erudi's log folder, which main may have to create before
 * the backend ever runs: the folder is marked as Erudi's, so Clear All Data
 * deletes it, log included, even when the backend never started.
 */
import { describe, it, expect, beforeEach, afterEach } from "vitest";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createAppLog } from "./appLog.js";
import { resolveDataLocations, listClearTargets, OWNERSHIP_SENTINEL } from "./dataLocations.js";

let home;
beforeEach(() => {
  home = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "erudi-applog-")));
});
afterEach(() => fs.rmSync(home, { recursive: true, force: true }));

const installed = () =>
  resolveDataLocations({
    platform: "linux",
    env: {},
    home,
    isPackaged: true,
    devBackendRoot: null,
  });

const open = (locations) =>
  createAppLog({
    file: locations.appLogFile,
    instanceRoot: locations.instanceRoot,
  });

describe("createAppLog", () => {
  it("writes the first line into a log folder it creates and marks, without any backend", () => {
    const locations = installed();
    const appLog = open(locations);
    appLog.prepare();
    appLog.append("first line\n");

    expect(fs.readFileSync(locations.appLogFile, "utf8")).toBe("first line\n");
    expect(fs.existsSync(path.join(locations.backendLogDir, OWNERSHIP_SENTINEL))).toBe(true);
    const targets = listClearTargets(locations, { userData: home, electronLogsDir: null });
    expect(targets).toContainEqual({
      path: locations.backendLogDir,
      owner: locations.backendLogDir,
    });
  });

  it("marks an installed app's log folder left unmarked", () => {
    const locations = installed();
    fs.mkdirSync(locations.backendLogDir, { recursive: true });
    open(locations).prepare();
    expect(fs.existsSync(path.join(locations.backendLogDir, OWNERSHIP_SENTINEL))).toBe(true);
  });

  it("never marks a log folder that was already under ERUDI_DATA_ROOT", () => {
    const locations = resolveDataLocations({
      platform: "linux",
      env: { ERUDI_DATA_ROOT: path.join(home, "instance") },
      home,
      isPackaged: true,
      devBackendRoot: null,
    });
    fs.mkdirSync(locations.backendLogDir, { recursive: true });
    const appLog = open(locations);
    appLog.prepare();
    appLog.append("line\n");
    expect(fs.existsSync(path.join(locations.backendLogDir, OWNERSHIP_SENTINEL))).toBe(false);
    expect(fs.readFileSync(locations.appLogFile, "utf8")).toBe("line\n");
  });

  it("creates the folder again when it was deleted under a running app", () => {
    // The start that finishes a Clear All Data deletes the log folder.
    const locations = installed();
    const appLog = open(locations);
    appLog.prepare();
    fs.rmSync(locations.backendLogDir, { recursive: true, force: true });
    appLog.append("after\n");
    expect(fs.readFileSync(locations.appLogFile, "utf8")).toBe("after\n");
    expect(fs.existsSync(path.join(locations.backendLogDir, OWNERSHIP_SENTINEL))).toBe(true);
  });
});
