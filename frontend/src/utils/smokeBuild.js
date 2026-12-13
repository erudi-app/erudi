/**
 * The smoke-build marker of the packaged app (#739).
 *
 * The full-app smoke gate (`app-build-smoke.yml`) packages the app with
 * `-c.extraMetadata.erudiSmokeBuild=true`: electron-builder writes the key into
 * the `package.json` it packs into the asar. A release, a local build and
 * `npm start` never carry it. It plays, for Electron, the part the compiled
 * `SMOKE_BUILD` flag plays for the frozen backend: a switch made for the
 * end-to-end tests is read only in a build made for them.
 *
 * The one switch it unlocks is `ERUDI_DISABLE_AUTOUPDATE=1`: the packaged smoke
 * app carries the version of `frontend/package.json`, older than every
 * published release, so its updater would offer the latest release as an
 * update in the middle of a test run. With the marker and the variable, main
 * does not load the updater at all.
 */
import path from "node:path";

/** The `package.json` key the smoke gate sets through electron-builder. */
export const SMOKE_BUILD_KEY = "erudiSmokeBuild";

/** The variable that turns the updater off, in a smoke build only. */
export const DISABLE_AUTOUPDATE_ENV = "ERUDI_DISABLE_AUTOUPDATE";

/**
 * Whether the packaged metadata carries the marker (the boolean electron-builder
 * writes for `=true`; nothing else counts).
 * @param {object | null | undefined} metadata - the app's `package.json`.
 * @returns {boolean}
 */
export function isSmokeBuild(metadata) {
  return metadata?.[SMOKE_BUILD_KEY] === true;
}

/**
 * Whether main must leave the updater unloaded: a smoke build started with
 * `ERUDI_DISABLE_AUTOUPDATE=1`, exactly.
 * @param {{metadata: object | null | undefined, env: object}} args
 * @returns {boolean}
 */
export function autoUpdateDisabled({ metadata, env }) {
  return isSmokeBuild(metadata) && env?.[DISABLE_AUTOUPDATE_ENV] === "1";
}

/**
 * The app's own `package.json` (inside the asar once packaged). A file that
 * cannot be read or parsed reads as no metadata, so as no marker: the updater
 * then behaves as in a release.
 * @param {string} appPath - `app.getAppPath()`.
 * @param {(file: string, encoding: string) => string} readFile - `fs.readFileSync`.
 * @returns {object}
 */
export function readAppMetadata(appPath, readFile) {
  try {
    const metadata = JSON.parse(readFile(path.join(appPath, "package.json"), "utf8"));
    return metadata && typeof metadata === "object" && !Array.isArray(metadata) ? metadata : {};
  } catch {
    // No marker readable: a release's behaviour, which is the safe side.
    return {};
  }
}

/**
 * Whether main must leave the updater unloaded, decided once at startup. An
 * unpackaged app (`npm start`) loads no updater anyway and reads nothing.
 * @param {{isPackaged: boolean, appPath: string,
 *   readFile: (file: string, encoding: string) => string, env: object}} args
 * @returns {boolean}
 */
export function isUpdaterSwitchedOff({ isPackaged, appPath, readFile, env }) {
  return isPackaged && autoUpdateDisabled({ metadata: readAppMetadata(appPath, readFile), env });
}

/**
 * The `loadUpdater` main hands to `setUpElectronPaths`: `load()` in a packaged
 * app whose updater is not switched off, `null` otherwise.
 * @param {{isPackaged: boolean, switchedOff: boolean, load: () => object | null}} args
 * @returns {() => object | null}
 */
export function createUpdaterLoader({ isPackaged, switchedOff, load }) {
  return () => (isPackaged && !switchedOff ? load() : null);
}
