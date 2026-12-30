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
import { createClearAllDataFlow, PENDING_CLEAR_FILE } from "./clearAllData.js";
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
    tmpdir: path.join(home, "tmp"),
    isPackaged: true,
    devBackendRoot: null,
  });

const open = (locations) =>
  createAppLog({
    file: locations.appLogFile,
    fallbackDir: path.join(home, "tmp"),
    instanceRoot: locations.instanceRoot,
  });

beforeEach(() => fs.mkdirSync(path.join(home, "tmp")));

describe("createAppLog", () => {
  it("writes the first line into a log folder it creates and marks, without any backend", () => {
    const locations = installed();
    const appLog = open(locations);
    expect(appLog.prepare()).toBe(locations.appLogFile);
    appLog.append("first line\n");

    expect(fs.readFileSync(locations.appLogFile, "utf8")).toBe("first line\n");
    expect(fs.existsSync(path.join(locations.backendLogDir, OWNERSHIP_SENTINEL))).toBe(true);
    const targets = listClearTargets(locations, {
      userData: home,
      electronLogsDir: null,
      appLogFile: locations.appLogFile,
    });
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
      tmpdir: path.join(home, "tmp"),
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

  it.each([
    [
      "a file stands where the log folder goes",
      (locations) => {
        fs.mkdirSync(path.dirname(locations.backendLogDir), { recursive: true });
        fs.writeFileSync(locations.backendLogDir, "");
      },
    ],
    [
      "the log cannot be written in the folder",
      (locations) => fs.mkdirSync(locations.appLogFile, { recursive: true }),
    ],
  ])("writes in the temporary folder when %s", (_name, block) => {
    const locations = installed();
    block(locations);
    const appLog = open(locations);
    const used = appLog.prepare();
    appLog.append("kept\n");
    expect(used).toBe(path.join(home, "tmp", "erudi-backend.log"));
    expect(fs.readFileSync(used, "utf8")).toBe("kept\n");
    // Clear All Data deletes the file that is really written.
    const targets = listClearTargets(locations, {
      userData: home,
      electronLogsDir: null,
      appLogFile: used,
    });
    expect(targets).toContainEqual({ path: used, owner: null });
  });
});

describe("Clear All Data and the app log", () => {
  const held = Object.assign(new Error("EBUSY"), { code: "EBUSY" });
  const versionFile = (locations) => `${locations.appLogFile}.version`;

  // A flow on the real targets and the real app log; the named file is held by
  // another program.
  function flowFor(locations, appLog, heldName) {
    const nothing = async () => {};
    return createClearAllDataFlow({
      context: { isPackaged: true, instanceRoot: null },
      available: true,
      rootRefused: false,
      confirm: async () => true,
      markQuitting: () => {},
      stopBackend: nothing,
      quietRenderer: nothing,
      clearStorage: nothing,
      silenceAppLog: () => {},
      targets: () =>
        listClearTargets(locations, {
          userData: path.join(home, "userData"),
          electronLogsDir: null,
          appLogFile: locations.appLogFile,
        }),
      isSafe: () => true,
      isOwned: (dir) => fs.existsSync(path.join(dir, OWNERSHIP_SENTINEL)),
      isForeign: () => false,
      markerPath: path.join(home, "userData", PENDING_CLEAR_FILE),
      showResult: nothing,
      showRootRefused: nothing,
      showGaveUp: nothing,
      showError: nothing,
      quit: () => {},
      log: (line) => appLog.append(`${line}\n`),
      logWarn: (line) => appLog.append(`${line}\n`),
      logError: (line) => appLog.append(`${line}\n`),
      rm: (target, options) =>
        path.basename(target) === heldName ? Promise.reject(held) : fs.promises.rm(target, options),
    });
  }

  function firstRun() {
    const locations = installed();
    const appLog = open(locations);
    appLog.prepare();
    appLog.append("old question\n");
    fs.writeFileSync(versionFile(locations), "1.0.0");
    fs.writeFileSync(path.join(locations.backendLogDir, "backend.log"), "x");
    return { locations, appLog };
  }

  it("deletes the app log even when another file of the log folder is held", async () => {
    const { locations, appLog } = firstRun();
    await flowFor(locations, appLog, "backend.log").clearFromMenu();
    expect(fs.existsSync(locations.appLogFile)).toBe(false);
    expect(fs.existsSync(versionFile(locations))).toBe(false);
  });

  it.each([
    ["the log folder", "backend.log"],
    ["the app log itself", "erudi-backend.log"],
  ])("the start that finishes a clear keeps its own lines, with %s left", async (_n, name) => {
    const { locations, appLog } = firstRun();
    await flowFor(locations, appLog, name).clearFromMenu();

    const next = open(locations);
    next.prepare();
    next.append("Erudi starting\n");
    fs.writeFileSync(versionFile(locations), "1.0.0");
    await flowFor(locations, next, null).finishPending();
    next.settle(versionFile(locations), "1.0.0");

    const log = fs.readFileSync(locations.appLogFile, "utf8");
    expect(log).toContain("Erudi starting\n");
    expect(log).toContain("Finishing the Clear All Data");
    expect(log).toContain("Clear All Data: finished");
    expect(log).not.toContain("old question");
    expect(log.match(/Erudi starting/g)).toHaveLength(1);
    expect(fs.readFileSync(versionFile(locations), "utf8")).toBe("1.0.0");
  });

  it("leaves a log nothing deleted as it is", () => {
    const { locations } = firstRun();
    const next = open(locations);
    next.prepare();
    next.append("Erudi starting\n");
    next.settle(versionFile(locations), "1.0.0");
    expect(fs.readFileSync(locations.appLogFile, "utf8")).toBe("old question\nErudi starting\n");
  });
});
