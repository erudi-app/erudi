// "Open the folder" (#541), main-process side: where a conversation's shell
// works, in the system's file manager. The window names a conversation, never
// a path: main reads the path from the backend itself, so nothing the window
// says can open another folder, or a file the system would run.

import path from "node:path";

/**
 * @param {object} deps
 * @param {(id: number) => Promise<{path: string, exists: boolean, chosen: boolean}>}
 *   deps.readWorkdir The backend's `GET /conversations/{id}/workdir`.
 * @param {(target: string) => boolean} deps.isOwnWorkdir A work folder of the
 *   agent's home (utils/dataLocations.js), required unless the user chose it.
 * @param {(target: string) => import("node:fs").Stats} deps.lstat
 * @param {{openPath: Function, showItemInFolder: Function}} deps.shell
 * @param {string} deps.platform
 * @param {(message: string) => void} deps.logWarn
 * @returns {(id: number) => Promise<{opened: boolean, chosen: boolean}>}
 */
export function createWorkdirOpener({
  readWorkdir,
  isOwnWorkdir,
  lstat,
  shell,
  platform,
  logWarn,
}) {
  return async (conversationId) => {
    if (!Number.isInteger(conversationId) || conversationId <= 0) {
      logWarn("Refused to open a folder: not a conversation");
      return { opened: false, chosen: false };
    }
    let workdir;
    try {
      workdir = await readWorkdir(conversationId);
    } catch (error) {
      logWarn(`Could not read the folder of conversation ${conversationId}: ${error.message}`);
      return { opened: false, chosen: false };
    }
    const chosen = workdir?.chosen === true;
    const target = workdir?.path;
    if (workdir?.exists !== true || typeof target !== "string") return { opened: false, chosen };
    if (!chosen && !isOwnWorkdir(target)) {
      logWarn(`Refused to open a folder outside the work folders: ${target}`);
      return { opened: false, chosen };
    }
    try {
      const st = lstat(target);
      if (!st.isDirectory() || st.isSymbolicLink()) return { opened: false, chosen };
    } catch {
      // Gone since the backend looked: nothing to open.
      return { opened: false, chosen };
    }
    // macOS runs or opens a bundle (`X.app`, a photo library) as a document:
    // such a folder is shown in the one that holds it.
    if (platform === "darwin" && path.posix.extname(target)) {
      shell.showItemInFolder(target);
      return { opened: true, chosen };
    }
    const failure = await shell.openPath(target);
    if (failure) logWarn(`Could not open the conversation's folder: ${failure}`);
    return { opened: !failure, chosen };
  };
}
