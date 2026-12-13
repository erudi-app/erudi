/**
 * The smoke-build marker and the one switch it unlocks (#739).
 *
 * `app-build-smoke.yml` packages the app with `-c.extraMetadata.erudiSmokeBuild=true`,
 * which electron-builder writes into the packaged `package.json`. Only then does
 * `ERUDI_DISABLE_AUTOUPDATE=1` turn the updater off: a release has no marker, so
 * no environment variable can switch its updates off.
 */
import { describe, expect, it, vi } from "vitest";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  DISABLE_AUTOUPDATE_ENV,
  SMOKE_BUILD_KEY,
  autoUpdateDisabled,
  createUpdaterLoader,
  isSmokeBuild,
  isUpdaterSwitchedOff,
  readAppMetadata,
} from "./smokeBuild";

const SMOKE = { name: "erudi", [SMOKE_BUILD_KEY]: true };
const RELEASE = { name: "erudi", version: "1.5.0" };

describe("isSmokeBuild", () => {
  it("is true only for the boolean marker electron-builder writes", () => {
    expect(SMOKE_BUILD_KEY).toBe("erudiSmokeBuild");
    expect(isSmokeBuild(SMOKE)).toBe(true);
    expect(isSmokeBuild(RELEASE)).toBe(false);
    expect(isSmokeBuild({ [SMOKE_BUILD_KEY]: "true" })).toBe(false);
    expect(isSmokeBuild({ [SMOKE_BUILD_KEY]: 1 })).toBe(false);
    expect(isSmokeBuild(null)).toBe(false);
    expect(isSmokeBuild(undefined)).toBe(false);
  });
});

describe("autoUpdateDisabled", () => {
  it("needs both the marker and the variable set to 1", () => {
    expect(DISABLE_AUTOUPDATE_ENV).toBe("ERUDI_DISABLE_AUTOUPDATE");
    const on = { [DISABLE_AUTOUPDATE_ENV]: "1" };
    expect(autoUpdateDisabled({ metadata: SMOKE, env: on })).toBe(true);
    // A release ignores the variable.
    expect(autoUpdateDisabled({ metadata: RELEASE, env: on })).toBe(false);
    expect(autoUpdateDisabled({ metadata: {}, env: on })).toBe(false);
    // Any other value leaves the updater as the user's settings have it.
    for (const value of [undefined, "", "0", "true", "yes", " 1"]) {
      const env = value === undefined ? {} : { [DISABLE_AUTOUPDATE_ENV]: value };
      expect(autoUpdateDisabled({ metadata: SMOKE, env })).toBe(false);
    }
  });
});

describe("readAppMetadata", () => {
  it("reads the package.json at the root of the app", () => {
    const seen = [];
    const readFile = (file, encoding) => {
      seen.push([file, encoding]);
      return JSON.stringify(SMOKE);
    };
    expect(readAppMetadata("/app.asar", readFile)).toEqual(SMOKE);
    expect(seen).toEqual([[path.join("/app.asar", "package.json"), "utf8"]]);
  });

  it("answers an empty object when the file cannot be read or parsed", () => {
    const missing = () => {
      throw Object.assign(new Error("ENOENT"), { code: "ENOENT" });
    };
    expect(readAppMetadata("/app.asar", missing)).toEqual({});
    expect(readAppMetadata("/app.asar", () => "{ not json")).toEqual({});
    expect(readAppMetadata("/app.asar", () => "[1, 2]")).toEqual({});
    expect(readAppMetadata("/app.asar", () => "null")).toEqual({});
  });
});

describe("isUpdaterSwitchedOff", () => {
  const readSmoke = () => JSON.stringify(SMOKE);
  const on = { [DISABLE_AUTOUPDATE_ENV]: "1" };

  it("is on for a packaged smoke app started with the variable", () => {
    expect(
      isUpdaterSwitchedOff({ isPackaged: true, appPath: "/a", readFile: readSmoke, env: on })
    ).toBe(true);
  });

  it("never reads the metadata of an unpackaged app (npm start)", () => {
    const readFile = vi.fn(readSmoke);
    expect(isUpdaterSwitchedOff({ isPackaged: false, appPath: "/a", readFile, env: on })).toBe(
      false
    );
    expect(readFile).not.toHaveBeenCalled();
  });

  it("is off for a release, whatever the environment", () => {
    const readRelease = () => JSON.stringify(RELEASE);
    expect(
      isUpdaterSwitchedOff({ isPackaged: true, appPath: "/a", readFile: readRelease, env: on })
    ).toBe(false);
  });
});

describe("createUpdaterLoader", () => {
  it("loads the updater only in a packaged app whose updater is not switched off", () => {
    const load = vi.fn(() => "updater");
    expect(createUpdaterLoader({ isPackaged: true, switchedOff: false, load })()).toBe("updater");
    expect(createUpdaterLoader({ isPackaged: true, switchedOff: true, load })()).toBeNull();
    expect(createUpdaterLoader({ isPackaged: false, switchedOff: false, load })()).toBeNull();
    expect(load).toHaveBeenCalledTimes(1);
  });
});

describe("main.js updater wiring", () => {
  const source = readFileSync(fileURLToPath(new URL("../main.js", import.meta.url)), "utf8");

  it("decides once, from the packaged metadata and the process environment", () => {
    expect(source).toMatch(
      /const updaterSwitchedOff = isUpdaterSwitchedOff\(\{\s*isPackaged: app\.isPackaged,\s*appPath: app\.getAppPath\(\),\s*readFile: fs\.readFileSync,\s*env: process\.env,\s*\}\);/
    );
  });

  it("loads the updater through the guarded loader and logs the switch", () => {
    expect(source).toMatch(
      /loadUpdater: createUpdaterLoader\(\{\s*isPackaged: app\.isPackaged,\s*switchedOff: updaterSwitchedOff,/
    );
    expect(source).toContain(
      "if (updaterSwitchedOff) {\n  log(`Automatic updates are off: smoke build started with ${DISABLE_AUTOUPDATE_ENV}=1`);"
    );
  });
});
