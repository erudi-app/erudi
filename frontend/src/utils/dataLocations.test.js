import { describe, it, expect, beforeEach, afterEach } from "vitest";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  resolveDataLocations,
  listClearTargets,
  isSafeToDelete,
  isUnsafeInstanceRoot,
  instanceRootFrom,
  OWNERSHIP_SENTINEL,
  PASTED_IMAGES_FOLDER,
  HOME_FOLDER_NAME,
  DATA_HOME_FOLDER,
  isConversationWorkdir,
} from "./dataLocations.js";

// The table the backend's runtime_paths.py is checked against too
// (backend/tests/test_runtime_paths.py): the folder Open data folder shows and
// Clear All Data empties is the backend's, on every platform.
const TABLE = JSON.parse(
  fs.readFileSync(
    fileURLToPath(
      new URL("../../../backend/tests/fixtures/runtime_paths_layout.json", import.meta.url)
    ),
    "utf8"
  )
);

// What Electron names its userData folder after: the installed app's name,
// then a run from source's.
const readFrontend = (name) =>
  fs.readFileSync(fileURLToPath(new URL(`../../${name}`, import.meta.url)), "utf8");
const APP_NAMES = [
  /^productName: (.+)$/m.exec(readFrontend("electron-builder.yml"))[1],
  JSON.parse(readFrontend("package.json")).productName,
];

const homeFor = (platform) => (platform === "win32" ? "C:\\Users\\me" : "/home/me");
const pathFor = (platform) => (platform === "win32" ? path.win32 : path.posix);
// Pure path arithmetic: nothing of these made-up paths exists on this machine.
const noRealpath = () => {
  throw Object.assign(new Error("ENOENT"), { code: "ENOENT" });
};

function locate(platform, env, extra = {}) {
  return resolveDataLocations({
    platform,
    env,
    home: homeFor(platform),
    tmpdir: platform === "win32" ? "C:\\Temp" : "/tmp",
    cwd: platform === "win32" ? "C:\\work" : "/work",
    isPackaged: true,
    devBackendRoot: null,
    ...extra,
  });
}

describe("resolveDataLocations: the backend's layout", () => {
  it("uses the ownership file name the backend writes", () => {
    expect(OWNERSHIP_SENTINEL).toBe(TABLE.ownership_sentinel);
  });

  it("writes pasted images in the folder whose files the backend deletes with a conversation", () => {
    expect(PASTED_IMAGES_FOLDER).toBe(TABLE.pasted_images_folder);
    const locations = locate("darwin", {});
    expect(locations.pastedImagesDir).toBe(
      path.posix.join(locations.dataDir, TABLE.pasted_images_folder)
    );
  });

  it.each(TABLE.cases.map((c) => [c.name, c]))("%s", (_name, c) => {
    const p = pathFor(c.platform);
    const home = homeFor(c.platform);
    // As in the table: empty and ~ values as is, the others under home.
    const env = Object.fromEntries(
      Object.entries(c.env).map(([key, value]) => [
        key,
        value === "" || value.startsWith("~") ? value : p.join(home, value),
      ])
    );
    const relative = (target) => p.relative(home, target).split(p.sep).join("/");

    const locations = locate(c.platform, env);

    expect(relative(locations.dataDir)).toBe(c.data_dir);
    expect(relative(locations.backendLogDir)).toBe(c.log_dir);
    expect(relative(locations.erudiHome)).toBe(c.home_dir);
    // The app log sits beside the backend's, on every platform.
    expect(relative(locations.appLogFile)).toBe(`${c.log_dir}/${TABLE.app_log_file}`);
    // Electron's userData, which the backend refuses and hides
    // (runtime_paths.electron_dirs): an instance's own folder, else Electron's
    // default, "<app data>/<app name>".
    const configHome = {
      darwin: p.join(home, "Library", "Application Support"),
      win32: env.APPDATA || p.join(home, "AppData", "Roaming"),
      linux: env.XDG_CONFIG_HOME || p.join(home, ".config"),
    }[c.platform];
    const electronDirs = locations.electronDir
      ? [locations.electronDir]
      : APP_NAMES.map((name) => p.join(configHome, name));
    expect(electronDirs.map(relative)).toEqual(c.electron_dirs);
  });

  it("uses the home folder names the backend uses", () => {
    expect(HOME_FOLDER_NAME).toBe(TABLE.home_folder_name);
    expect(DATA_HOME_FOLDER).toBe(TABLE.data_home_folder);
  });

  it("uses the repository's backend folder in a dev run", () => {
    const locations = locate("darwin", {}, { isPackaged: false, devBackendRoot: "/src/backend" });
    expect(locations.dataDir).toBe("/src/backend/data");
    expect(locations.backendLogDir).toBe("/src/backend/logs");
    // Never the installed app's ~/.erudi.
    expect(locations.erudiHome).toBe("/src/backend/data/home");
  });

  it("keeps the app log of a run from source beside the repository's backend.log", () => {
    const locations = locate("darwin", {}, { isPackaged: false, devBackendRoot: "/src/backend" });
    expect(locations.appLogFile).toBe(`/src/backend/logs/${TABLE.app_log_file}`);
  });

  it("names the Electron folder of an ERUDI_DATA_ROOT instance", () => {
    const locations = locate("linux", { ERUDI_DATA_ROOT: "/srv/qa" });
    expect(locations.instanceRoot).toBe("/srv/qa");
    expect(locations.electronDir).toBe("/srv/qa/electron");
  });

  it("has no instance root by default", () => {
    const locations = locate("darwin", {});
    expect(locations.instanceRoot).toBeNull();
    expect(locations.electronDir).toBeNull();
  });
});

describe("instanceRootFrom: ~ and relative roots, as the backend reads them", () => {
  const resolve = (platform, raw) =>
    instanceRootFrom(
      { ERUDI_DATA_ROOT: raw },
      { platform, home: homeFor(platform), cwd: platform === "win32" ? "C:\\work" : "/work" }
    );

  it.each([
    ["linux", "~", "/home/me"],
    ["linux", "~/qa", "/home/me/qa"],
    ["linux", "~bob/qa", "/home/bob/qa"],
    ["linux", "qa", "/work/qa"],
    ["linux", "../qa", "/qa"],
    ["win32", "~\\qa", "C:\\Users\\me\\qa"],
    ["win32", "~/qa", "C:\\Users\\me\\qa"],
    ["win32", "~bob\\qa", "C:\\Users\\bob\\qa"],
    ["win32", "qa", "C:\\work\\qa"],
  ])("%s: %s -> %s", (platform, raw, expected) => {
    expect(resolve(platform, raw)).toBe(expected);
  });

  it("is null when unset or empty", () => {
    expect(instanceRootFrom({}, { platform: "linux", home: "/home/me", cwd: "/" })).toBeNull();
    expect(
      instanceRootFrom({ ERUDI_DATA_ROOT: "" }, { platform: "linux", home: "/home/me", cwd: "/" })
    ).toBeNull();
  });
});

describe("listClearTargets", () => {
  const electron = (userData, electronLogsDir, appLogFile) => ({
    userData,
    electronLogsDir,
    appLogFile,
  });
  // The app log, its rotated copy and its version file, in `dir`.
  const appLogs = (dir, owner, separator = "/") =>
    ["erudi-backend.log", "erudi-backend.old.log", "erudi-backend.log.version"].map((name) => ({
      path: `${dir}${separator}${name}`,
      owner,
    }));

  it("macOS: Erudi's own folders, each guarded by its ownership file, never the shared root", () => {
    const locations = locate("darwin", {});
    const targets = listClearTargets(
      locations,
      electron(
        "/home/me/Library/Application Support/Erudi",
        "/home/me/Library/Logs/Erudi",
        locations.appLogFile
      )
    );
    const data = "/home/me/Library/Application Support/erudi/backend/prod/data";
    expect(targets).toEqual([
      // Before the folder: a file held in it must not keep them.
      ...appLogs("/home/me/Library/Logs/erudi", "/home/me/Library/Logs/erudi"),
      { path: "/home/me/Library/Application Support/erudi/backend", owner: data },
      { path: "/home/me/Library/Logs/erudi", owner: "/home/me/Library/Logs/erudi" },
      { path: "/home/me/.erudi", owner: "/home/me/.erudi" },
      { path: "/home/me/Library/Application Support/erudi/pasted-images", owner: null },
      { path: "/home/me/Library/Logs/Erudi", owner: "/home/me/Library/Logs/Erudi" },
      { path: "/home/me/Library/Application Support/Erudi/last-seen-version", owner: null },
      { path: "/home/me/Library/Application Support/Erudi/update-notes.json", owner: null },
      // What released versions wrote in the temporary folder.
      ...appLogs("/tmp", null),
    ]);
  });

  it("Windows: the backend folder and logs under LOCALAPPDATA, the Electron logs under APPDATA", () => {
    const targets = listClearTargets(
      locate("win32", { LOCALAPPDATA: "C:\\Users\\me\\AppData\\Local" }),
      {
        userData: "C:\\Users\\me\\AppData\\Roaming\\Erudi",
        electronLogsDir: "C:\\Users\\me\\AppData\\Roaming\\Erudi\\logs",
        appLogFile: "C:\\Users\\me\\AppData\\Local\\erudi\\logs\\erudi-backend.log",
      }
    );
    expect(targets.map((t) => t.path)).toEqual([
      ...appLogs("C:\\Users\\me\\AppData\\Local\\erudi\\logs", null, "\\").map((t) => t.path),
      "C:\\Users\\me\\AppData\\Local\\erudi\\backend",
      "C:\\Users\\me\\AppData\\Local\\erudi\\logs",
      "C:\\Users\\me\\.erudi",
      "C:\\Users\\me\\AppData\\Local\\erudi\\pasted-images",
      "C:\\Users\\me\\AppData\\Roaming\\Erudi\\logs",
      "C:\\Users\\me\\AppData\\Roaming\\Erudi\\last-seen-version",
      "C:\\Users\\me\\AppData\\Roaming\\Erudi\\update-notes.json",
      ...appLogs("C:\\Temp", null, "\\").map((t) => t.path),
    ]);
  });

  it("Linux: the XDG data and state folders, and the pasted images an earlier version put under ~/Library", () => {
    const locations = locate("linux", {});
    const targets = listClearTargets(
      locations,
      electron("/home/me/.config/Erudi", "/home/me/.config/Erudi/logs", locations.appLogFile)
    );
    expect(targets.slice(3, 8).map((t) => t.path)).toEqual([
      "/home/me/.local/share/erudi/backend",
      "/home/me/.local/state/erudi/logs",
      "/home/me/.erudi",
      "/home/me/Library/Application Support/erudi/pasted-images",
      "/home/me/.config/Erudi/logs",
    ]);
  });

  it("ERUDI_DATA_ROOT: every target needs its ownership file, the root is never one", () => {
    const targets = listClearTargets(locate("linux", { ERUDI_DATA_ROOT: "/srv/qa" }), {
      userData: "/srv/qa/electron",
      electronLogsDir: "/srv/qa/electron/logs",
      appLogFile: "/srv/qa/logs/erudi-backend.log",
    });
    // Nothing in the temporary folder: an instance never wrote there.
    expect(targets).toEqual([
      ...appLogs("/srv/qa/logs", "/srv/qa/logs"),
      { path: "/srv/qa/data", owner: "/srv/qa/data" },
      { path: "/srv/qa/logs", owner: "/srv/qa/logs" },
      { path: "/srv/qa/electron/logs", owner: "/srv/qa/electron/logs" },
      { path: "/srv/qa/electron/last-seen-version", owner: "/srv/qa/electron" },
      { path: "/srv/qa/electron/update-notes.json", owner: "/srv/qa/electron" },
    ]);
  });

  it("ERUDI_HOME_DIR: the home it names is deleted only with its own ownership file", () => {
    const targets = listClearTargets(
      locate("linux", { ERUDI_DATA_ROOT: "/srv/qa", ERUDI_HOME_DIR: "/srv/agent-home" }),
      {
        userData: "/srv/qa/electron",
        electronLogsDir: null,
        appLogFile: "/srv/qa/logs/erudi-backend.log",
      }
    );
    expect(targets.slice(3, 6)).toEqual([
      { path: "/srv/qa/data", owner: "/srv/qa/data" },
      { path: "/srv/qa/logs", owner: "/srv/qa/logs" },
      { path: "/srv/agent-home", owner: "/srv/agent-home" },
    ]);
  });
});

describe("isUnsafeInstanceRoot", () => {
  const check = (root, platform = "linux") =>
    isUnsafeInstanceRoot(root, { platform, home: homeFor(platform), realpath: noRealpath });

  it("refuses the home folder, a folder above it, and a file system or drive root", () => {
    expect(check("/home/me")).toBe(true);
    expect(check("/home")).toBe(true);
    expect(check("/")).toBe(true);
    expect(check("C:\\", "win32")).toBe(true);
    expect(check("C:\\Users", "win32")).toBe(true);
  });

  it("refuses the home folder spelled with another case where the file system ignores it", () => {
    expect(check("/HOME/ME", "darwin")).toBe(true);
    expect(check("c:\\users\\ME", "win32")).toBe(true);
  });

  it("accepts a folder inside the home folder, or elsewhere", () => {
    expect(check("/home/me/qa")).toBe(false);
    expect(check("/srv/qa")).toBe(false);
  });
});

describe("isSafeToDelete", () => {
  const guard = {
    platform: "linux",
    home: "/home/me",
    protectedDirs: ["/srv/qa", "/srv/qa/electron"],
    realpath: noRealpath,
  };

  it("accepts a folder Erudi owns", () => {
    expect(isSafeToDelete("/srv/qa/data", guard)).toBe(true);
    expect(isSafeToDelete("/home/me/.local/share/erudi/backend", guard)).toBe(true);
  });

  it("refuses the file system root, the home folder and anything above it", () => {
    for (const target of ["/", "/home", "/home/me", "/home/me/"]) {
      expect(isSafeToDelete(target, guard)).toBe(false);
    }
  });

  it("refuses a root it does not own and anything above it", () => {
    for (const target of ["/srv/qa", "/srv/qa/electron", "/srv"]) {
      expect(isSafeToDelete(target, guard)).toBe(false);
    }
  });

  it("refuses a relative or empty path", () => {
    expect(isSafeToDelete("data", guard)).toBe(false);
    expect(isSafeToDelete("", guard)).toBe(false);
  });

  it("refuses a Windows drive root and the home folder in another case", () => {
    const win = {
      platform: "win32",
      home: "C:\\Users\\me",
      protectedDirs: [],
      realpath: noRealpath,
    };
    expect(isSafeToDelete("C:\\", win)).toBe(false);
    expect(isSafeToDelete("c:\\USERS\\me", win)).toBe(false);
    expect(isSafeToDelete("C:\\Users\\me\\AppData\\Local\\erudi\\backend", win)).toBe(true);
  });

  describe("on the real file system", () => {
    let dir;
    beforeEach(() => {
      dir = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "erudi-guard-")));
    });
    afterEach(() => {
      fs.rmSync(dir, { recursive: true, force: true });
    });

    it("sees through a symlink that leads to the home folder", () => {
      const home = path.join(dir, "home");
      fs.mkdirSync(home);
      const alias = path.join(dir, "alias");
      fs.symlinkSync(home, alias);
      const realGuard = { platform: process.platform, home, protectedDirs: [] };
      expect(isSafeToDelete(alias, realGuard)).toBe(false);
      expect(isSafeToDelete(path.join(home, "erudi"), realGuard)).toBe(true);
    });
  });
});

describe("isConversationWorkdir: what Open the folder may open", () => {
  const id = "0b1c2d3e-4f50-4617-8899-aabbccddeeff";
  it("accepts a work folder of the agent's home", () => {
    expect(
      isConversationWorkdir(`/home/me/.erudi/conversations/${id}`, {
        platform: "linux",
        erudiHome: "/home/me/.erudi",
      })
    ).toBe(true);
    expect(
      isConversationWorkdir(`C:\\Users\\me\\.erudi\\conversations\\${id}`, {
        platform: "win32",
        erudiHome: "C:\\Users\\me\\.erudi",
      })
    ).toBe(true);
  });

  it("refuses anything else: another folder, a path that climbs out, a non-UUID name", () => {
    const where = { platform: "linux", erudiHome: "/home/me/.erudi" };
    expect(isConversationWorkdir("/home/me", where)).toBe(false);
    expect(isConversationWorkdir(`/home/me/.erudi/conversations/${id}/../../..`, where)).toBe(
      false
    );
    expect(isConversationWorkdir("/home/me/.erudi/conversations/notes", where)).toBe(false);
    expect(isConversationWorkdir(`/home/me/.erudi/mirrors/${id}`, where)).toBe(false);
    expect(isConversationWorkdir(`conversations/${id}`, where)).toBe(false);
    expect(isConversationWorkdir(null, where)).toBe(false);
  });

  it("on disk, opens only a real folder: never a symlink or a file at that path", () => {
    const where = { platform: "linux", erudiHome: "/home/me/.erudi" };
    const target = `/home/me/.erudi/conversations/${id}`;
    const entry = (dir, link) => () => ({ isDirectory: () => dir, isSymbolicLink: () => link });
    expect(isConversationWorkdir(target, where, { lstat: entry(true, false) })).toBe(true);
    expect(isConversationWorkdir(target, where, { lstat: entry(false, true) })).toBe(false);
    expect(isConversationWorkdir(target, where, { lstat: entry(false, false) })).toBe(false);
    const missing = () => {
      throw Object.assign(new Error("ENOENT"), { code: "ENOENT" });
    };
    expect(isConversationWorkdir(target, where, { lstat: missing })).toBe(false);
  });
});
