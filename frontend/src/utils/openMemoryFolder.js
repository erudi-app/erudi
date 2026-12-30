// "Open the folder" of the memories (#578), main-process side: the global
// memory's folder, or a conversation's notes, in the system's file manager. The
// window names a conversation or nothing, never a path: the backend answers the
// folder, and main opens it only when it is one of the agent's home.

import path from "node:path";
import { isConversationWorkdir } from "./dataLocations";

const isMemoryFolder = (target, locations) =>
  path.resolve(target) === path.join(path.resolve(locations.erudiHome), "memory") ||
  (path.basename(target) === "notes" && isConversationWorkdir(path.dirname(target), locations));

/**
 * @param {object} deps
 * @param {(query: string) => Promise<{path: string}>} deps.makeFolder The
 *   backend's `POST /memory/folder`.
 * @param {{erudiHome: string, platform: string}} deps.dataLocations
 * @param {(target: string) => import("node:fs").Stats} deps.stat
 * @param {{openPath: Function}} deps.shell
 * @param {(message: string) => void} deps.logWarn
 * @returns {(conversationId?: number | string | null) => Promise<boolean>}
 *   Whether it opened.
 */
export function createMemoryFolderOpener({ makeFolder, dataLocations, stat, shell, logWarn }) {
  return async (conversationId = null) => {
    let failure;
    try {
      const id = Number(conversationId);
      const query = Number.isInteger(id) && id > 0 ? `?conversation_id=${id}` : "";
      const { path: target } = await makeFolder(query);
      if (!isMemoryFolder(target, dataLocations)) {
        logWarn(`Refused to open a folder that is not the memory's: ${target}`);
        return false;
      }
      failure = stat(target).isDirectory() ? await shell.openPath(target) : "not a folder";
    } catch (error) {
      failure = error.message;
    }
    if (failure) logWarn(`Could not open the memory's folder: ${failure}`);
    return !failure;
  };
}
