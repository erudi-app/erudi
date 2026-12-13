/**
 * The smoke-build marker and the one switch it unlocks (#739).
 *
 * `app-build-smoke.yml` packages the app with `-c.extraMetadata.erudiSmokeBuild=true`,
 * which electron-builder writes into the packaged `package.json`. Only then does
 * `ERUDI_DISABLE_AUTOUPDATE=1` turn the updater off: a release has no marker, so
 * no environment variable can switch its updates off.
 */
import { describe, expect, it } from "vitest";
import path from "node:path";
import {
  DISABLE_AUTOUPDATE_ENV,
  SMOKE_BUILD_KEY,
  autoUpdateDisabled,
  isSmokeBuild,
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
