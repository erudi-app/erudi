// Where Erudi keeps what it stores, seen from the Electron main process.
//
// The backend decides where its data and logs live
// (backend/src/launcher/runtime_paths.py). Main needs the same folders when
// the backend cannot answer: Open data folder works with the backend down,
// and Clear All Data stops it before deleting anything. So the layout is
// computed here too, and both sides are checked against one table,
// backend/tests/fixtures/runtime_paths_layout.json: neither can move a folder
// without failing a test until the other follows.
//
// Pure apart from `realpath`, which is injectable: the platform, the
// environment and the home folder are arguments, so the tests can resolve
// every platform's layout from any machine.

import fs from "node:fs";
import path from "node:path";

const APP_NAME = "erudi";

// The file that marks a folder as Erudi's (runtime_paths.OWNERSHIP_SENTINEL;
// the shared table pins the name). Clear All Data deletes a folder only when
// it carries this file.
export const OWNERSHIP_SENTINEL = ".erudi-owned";

// The folder, inside the data folder, where a pasted image is written
// (utils/pastedImage.js). The backend removes a conversation's pasted images
// from it, and only from it, when the conversation is deleted
// (runtime_paths.PASTED_IMAGES_FOLDER; both pinned by
// backend/tests/fixtures/runtime_paths_layout.json).
export const PASTED_IMAGES_FOLDER = "pasted-images";

// Main's own log, in the backend's log folder (both pinned by
// backend/tests/fixtures/runtime_paths_layout.json).
const APP_LOG_FILE = "erudi-backend.log";
const OLD_APP_LOG_FILE = "erudi-backend.old.log";

/**
 * The three files of the app log `logFile`: the log, its one rotated copy and
 * the version file (utils/appLogVersion.js), side by side.
 */
export function appLogSet(logFile, p = path) {
  return {
    log: logFile,
    old: p.join(p.dirname(logFile), OLD_APP_LOG_FILE),
    version: `${logFile}.version`,
  };
}

// The agent's home (runtime_paths.home_dir): the conversations' work folders
// and the shell's mirrors. An installed app keeps it in the user's home folder
// (HOME_FOLDER_NAME); a run from source and an ERUDI_DATA_ROOT instance in
// their data folder (DATA_HOME_FOLDER), so neither ever touches the installed
// app's; ERUDI_HOME_DIR names it explicitly. Both names are pinned by
// backend/tests/fixtures/runtime_paths_layout.json.
export const HOME_FOLDER_NAME = ".erudi";
export const DATA_HOME_FOLDER = "home";

// Electron's own files that Erudi writes in the user data folder (main.js,
// "Updated to X.Y.Z"). The rest of that folder is Chromium's profile, which
// Clear All Data empties through the session, not by deleting files under a
// running Chromium.
export const LAST_SEEN_VERSION_FILE = "last-seen-version";
export const UPDATE_NOTES_FILE = "update-notes.json";
export const ELECTRON_OWN_FILES = [LAST_SEEN_VERSION_FILE, UPDATE_NOTES_FILE];

const pathFor = (platform) => (platform === "win32" ? path.win32 : path.posix);

/**
 * `~` expanded the way Python's expanduser does: `~` and `~/x` (and `~\x` on
 * Windows) under the home folder. `~user` names a sibling of the home folder,
 * which is what Windows does and what the usual /home or /Users layout gives
 * on POSIX; main hands the backend the absolute result, so both sides always
 * use the same folder whatever a particular system's user database says.
 */
function expandHome(raw, { platform, home }) {
  if (!raw.startsWith("~")) return raw;
  const p = pathFor(platform);
  const separators = platform === "win32" ? ["/", "\\"] : ["/"];
  let end = raw.length;
  for (const sep of separators) {
    const at = raw.indexOf(sep);
    if (at !== -1 && at < end) end = at;
  }
  const user = raw.slice(1, end);
  const rest = raw.slice(end + 1);
  const base = user ? p.join(p.dirname(home), user) : home;
  return rest ? p.join(base, rest) : base;
}

/**
 * The ERUDI_DATA_ROOT instance root, `~` expanded and made absolute against
 * `cwd`, or null when unset or empty. main.js writes the result back into its
 * environment, so the backend it spawns receives this absolute path.
 */
export function instanceRootFrom(env, { platform, home, cwd }) {
  const raw = env.ERUDI_DATA_ROOT;
  if (!raw) return null;
  const p = pathFor(platform);
  return p.resolve(cwd, expandHome(raw, { platform, home }));
}

/**
 * The ERUDI_HOME_DIR folder, `~` expanded and made absolute against `cwd`, or
 * null when unset or empty. main.js writes the result back into its
 * environment, as it does for ERUDI_DATA_ROOT.
 */
export function homeDirFrom(env, { platform, home, cwd }) {
  const raw = env.ERUDI_HOME_DIR;
  if (!raw) return null;
  const p = pathFor(platform);
  return p.resolve(cwd, expandHome(raw, { platform, home }));
}

/**
 * @param {object} input
 * @param {string} input.platform `process.platform`.
 * @param {object} input.env `process.env`.
 * @param {string} input.home `os.homedir()`.
 * @param {string} input.tmpdir `os.tmpdir()`.
 * @param {string} input.cwd `process.cwd()`, for a relative ERUDI_DATA_ROOT.
 * @param {boolean} input.isPackaged `app.isPackaged`.
 * @param {string|null} input.devBackendRoot The repository's `backend/`
 *   folder, used by a dev run (the backend runs from source there).
 * @returns {{
 *   platform: string, dataDir: string, backendLogDir: string, appLogFile: string,
 *   pastedImagesDir: string, backendHome: string, legacyPastedImagesDir: string|null,
 *   legacyAppLogFiles: string[], instanceRoot: string|null, electronDir: string|null, erudiHome: string,
 *   erudiHomeOverridden: boolean,
 * }}
 *   `dataDir` is the backend's data folder (Open data folder); `backendHome`
 *   the folder Clear All Data deletes for it (the data folder itself, or the
 *   `backend` folder above `prod/data` in an installed app); `appLogFile`
 *   main's own log, in `backendLogDir`; `legacyAppLogFiles` what released
 *   versions of the installed app wrote in the temporary folder; `erudiHome` the agent's home,
 *   `erudiHomeOverridden` whether ERUDI_HOME_DIR named it.
 */
export function resolveDataLocations({
  platform,
  env,
  home,
  tmpdir,
  cwd = "/",
  isPackaged,
  devBackendRoot,
}) {
  const p = pathFor(platform);
  const instanceRoot = instanceRootFrom(env, { platform, home, cwd });

  let dataDir;
  let backendLogDir;
  let backendHome;
  let legacyPastedImagesDir = null;
  if (instanceRoot) {
    dataDir = p.join(instanceRoot, "data");
    backendLogDir = p.join(instanceRoot, "logs");
    backendHome = dataDir;
  } else if (!isPackaged) {
    dataDir = p.join(devBackendRoot, "data");
    backendLogDir = p.join(devBackendRoot, "logs");
    backendHome = dataDir;
  } else {
    let appRoot;
    if (platform === "darwin") {
      appRoot = p.join(home, "Library", "Application Support", APP_NAME);
      backendLogDir = p.join(home, "Library", "Logs", APP_NAME);
    } else if (platform === "win32") {
      const localAppData = env.LOCALAPPDATA || p.join(home, "AppData", "Local");
      appRoot = p.join(localAppData, APP_NAME);
      backendLogDir = p.join(appRoot, "logs");
    } else {
      const dataHome = env.XDG_DATA_HOME || p.join(home, ".local", "share");
      const stateHome = env.XDG_STATE_HOME || p.join(home, ".local", "state");
      appRoot = p.join(dataHome, APP_NAME);
      backendLogDir = p.join(stateHome, APP_NAME, "logs");
    }
    backendHome = p.join(appRoot, "backend");
    dataDir = p.join(backendHome, "prod", "data");
    // Before pasted images moved into the data folder they were written under
    // %LOCALAPPDATA%\erudi on Windows and under ~/Library/Application
    // Support/erudi everywhere else -- Linux included. Clear All Data still
    // removes what an earlier version left there.
    const legacyRoot =
      platform === "win32"
        ? p.join(env.LOCALAPPDATA || p.join(home, "AppData", "Local"), APP_NAME)
        : p.join(home, "Library", "Application Support", APP_NAME);
    legacyPastedImagesDir = p.join(legacyRoot, "pasted-images");
  }

  const homeOverride = homeDirFrom(env, { platform, home, cwd });
  let erudiHome = homeOverride;
  if (!erudiHome) {
    erudiHome =
      isPackaged && !instanceRoot
        ? p.join(home, HOME_FOLDER_NAME)
        : p.join(dataDir, DATA_HOME_FOLDER);
  }

  return {
    platform,
    dataDir,
    backendLogDir,
    appLogFile: p.join(backendLogDir, APP_LOG_FILE),
    // An ERUDI_DATA_ROOT instance and a run from source never wrote there.
    legacyAppLogFiles:
      isPackaged && !instanceRoot ? Object.values(appLogSet(p.join(tmpdir, APP_LOG_FILE), p)) : [],
    pastedImagesDir: p.join(dataDir, PASTED_IMAGES_FOLDER),
    backendHome,
    legacyPastedImagesDir,
    instanceRoot,
    electronDir: instanceRoot ? p.join(instanceRoot, "electron") : null,
    erudiHome,
    erudiHomeOverridden: Boolean(homeOverride),
  };
}

/**
 * Everything Clear All Data deletes, in order: the backend's folders, the
 * agent's home when it is not inside them (its own ownership file guards it:
 * a folder ERUDI_HOME_DIR names is Erudi's only if Erudi created it), the
 * pasted images an earlier
 * version left elsewhere, the Electron logs, Erudi's own files in the
 * Electron user data folder, and the app log an earlier version left in the
 * temporary folder. The app log in use comes first, file by file: a file held
 * in its folder must not keep it.
 *
 * Each target names its `owner`: the folder whose OWNERSHIP_SENTINEL must be
 * present for the target to be deleted, or null when the whole path is fixed
 * by Erudi with no part a user chose (an `erudi` folder in the platform's
 * app-data location, a file named after the app log in the temporary folder).
 * Under ERUDI_DATA_ROOT every target has an owner.
 *
 * @param {ReturnType<typeof resolveDataLocations>} locations
 * @param {object} electron
 * @param {string} electron.userData `app.getPath("userData")`.
 * @param {string|null} electron.electronLogsDir `app.getPath("logs")`, or
 *   null when electron-log writes nothing (a dev run without an instance
 *   root: there that folder is the installed app's).
 * @param {string} electron.appLogFile The app log really written.
 * @returns {{path: string, owner: string|null}[]}
 */
export function listClearTargets(locations, { userData, electronLogsDir, appLogFile }) {
  const p = pathFor(locations.platform);
  const underRoot = Boolean(locations.instanceRoot);
  // Outside Erudi's log folder, the log is in the temporary folder, under
  // its own names (utils/appLog.js).
  const appLogOwner =
    p.dirname(appLogFile) === locations.backendLogDir ? locations.backendLogDir : null;
  const targets = [
    ...Object.values(appLogSet(appLogFile, p)).map((file) => ({ path: file, owner: appLogOwner })),
    { path: locations.backendHome, owner: locations.dataDir },
    { path: locations.backendLogDir, owner: locations.backendLogDir },
  ];
  // Inside the data folder (a run from source, an ERUDI_DATA_ROOT instance),
  // the home goes with it.
  if (!containsOrIs(locations.backendHome, locations.erudiHome, p)) {
    targets.push({ path: locations.erudiHome, owner: locations.erudiHome });
  }
  if (locations.legacyPastedImagesDir) {
    targets.push({ path: locations.legacyPastedImagesDir, owner: null });
  }
  if (electronLogsDir) targets.push({ path: electronLogsDir, owner: electronLogsDir });
  for (const name of ELECTRON_OWN_FILES) {
    targets.push({ path: p.join(userData, name), owner: underRoot ? userData : null });
  }
  for (const file of locations.legacyAppLogFiles) {
    targets.push({ path: file, owner: null });
  }
  const seen = new Set();
  return targets.filter((target) => !seen.has(target.path) && seen.add(target.path));
}

/**
 * A path in a form two spellings of the same folder share: symlinks of its
 * longest existing part resolved, and case-folded where the file system
 * ignores case (macOS and Windows by default).
 */
export function canonicalPath(target, { platform, realpath = fs.realpathSync.native }) {
  const p = pathFor(platform);
  let head = p.resolve(target);
  const tail = [];
  for (;;) {
    try {
      head = realpath(head);
      break;
    } catch {
      // Not there (yet): resolve the part that exists.
      const parent = p.dirname(head);
      if (parent === head) break;
      tail.unshift(p.basename(head));
      head = parent;
    }
  }
  const joined = p.join(head, ...tail);
  return platform === "darwin" || platform === "win32" ? joined.toLowerCase() : joined;
}

function containsOrIs(container, inner, p) {
  const relative = p.relative(container, inner);
  return relative === "" || (!relative.startsWith("..") && !p.isAbsolute(relative));
}

const isFileSystemRoot = (resolved, p) => p.parse(resolved).root === resolved;

/**
 * Whether an ERUDI_DATA_ROOT is too broad for Clear All Data: a file system
 * or drive root, the home folder, or a folder above it.
 */
export function isUnsafeInstanceRoot(root, { platform, home, realpath }) {
  const p = pathFor(platform);
  const canonicalRoot = canonicalPath(root, { platform, realpath });
  if (isFileSystemRoot(canonicalRoot, p)) return true;
  return containsOrIs(canonicalRoot, canonicalPath(home, { platform, realpath }), p);
}

/**
 * Last check before a recursive delete, on canonical paths: the target is
 * absolute, and neither a file system root, the home folder or one of its
 * ancestors, nor a root Erudi does not own (the ERUDI_DATA_ROOT folder, the
 * Electron user data folder) or one of their ancestors.
 */
export function isSafeToDelete(target, { platform, home, protectedDirs, realpath }) {
  const p = pathFor(platform);
  if (typeof target !== "string" || !target || !p.isAbsolute(target)) return false;
  const canonicalTarget = canonicalPath(target, { platform, realpath });
  if (isFileSystemRoot(canonicalTarget, p)) return false;
  return ![home, ...protectedDirs]
    .filter(Boolean)
    .some((dir) => containsOrIs(canonicalTarget, canonicalPath(dir, { platform, realpath }), p));
}

const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;

/**
 * Whether `target` names a conversation's work folder: a folder directly in
 * the agent's home `conversations` folder, named by a UUID
 * (backend/src/domains/conversations/workdirs.py), and, with `lstat`, a real
 * folder on disk (never a symlink, never a file the shell would run).
 * "Open the folder" opens nothing else, whatever path the renderer passes.
 */
export function isConversationWorkdir(target, { platform, erudiHome }, { lstat = null } = {}) {
  const p = pathFor(platform);
  if (typeof target !== "string" || !target || !p.isAbsolute(target)) return false;
  const resolved = p.resolve(target);
  const shaped =
    p.dirname(resolved) === p.join(p.resolve(erudiHome), "conversations") &&
    UUID_PATTERN.test(p.basename(resolved));
  if (!shaped || !lstat) return shaped;
  try {
    const st = lstat(resolved);
    return st.isDirectory() && !st.isSymbolicLink();
  } catch {
    // Not there: nothing to open.
    return false;
  }
}
