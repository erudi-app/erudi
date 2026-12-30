// "Open the folder" of the Memory card (#578), main-process side: the global
// memory's folder in the system's file manager. The window asks, it names
// nothing: the backend makes the folder if it does not exist yet, and main
// opens it only when it is the one it expects in the agent's home.

import path from "node:path";

/**
 * @param {object} deps
 * @param {() => Promise<{path: string}>} deps.makeFolder The backend's
 *   `POST /memory/folder`.
 * @param {string} deps.erudiHome The agent's home (utils/dataLocations.js).
 * @param {(target: string) => import("node:fs").Stats} deps.lstat
 * @param {{openPath: Function}} deps.shell
 * @param {(message: string) => void} deps.logWarn
 * @returns {() => Promise<boolean>} Whether it opened.
 */
export function createMemoryFolderOpener({ makeFolder, erudiHome, lstat, shell, logWarn }) {
  return async () => {
    let failure;
    try {
      const { path: target } = await makeFolder();
      if (path.resolve(target) !== path.join(path.resolve(erudiHome), "memory")) {
        logWarn(`Refused to open a folder that is not the memory's: ${target}`);
        return false;
      }
      const st = lstat(target);
      failure =
        st.isDirectory() && !st.isSymbolicLink() ? await shell.openPath(target) : "not a folder";
    } catch (error) {
      failure = error.message;
    }
    if (failure) logWarn(`Could not open the memory's folder: ${failure}`);
    return !failure;
  };
}
