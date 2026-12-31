// "Open the folder" of the memories (#578) and of the skills (#542),
// main-process side: the global memory's folder, a conversation's notes or the
// skills folder, in the system's file manager. The
// window names a conversation or nothing, never a path: the backend answers the
// folder, and main opens it only when it is one of the agent's home.

import path from "node:path";
import { isConversationWorkdir } from "./dataLocations";

const isMemoryFolder = (target, locations) =>
  path.resolve(target) === path.join(path.resolve(locations.erudiHome), "memory") ||
  (path.basename(target) === "notes" && isConversationWorkdir(path.dirname(target), locations));

/**
 * What opens a folder of the agent's home that the backend answers.
 * @param {object} deps
 * @param {string} deps.what The folder, in the log's words.
 * @param {(asked: *) => Promise<{path: string}>} deps.ask The backend's answer.
 * @param {(target: string) => boolean} deps.isExpected
 * @param {(target: string) => import("node:fs").Stats} deps.stat
 * @param {{openPath: Function}} deps.shell
 * @param {(message: string) => void} deps.logWarn
 * @returns {(asked?: *) => Promise<boolean>} Whether it opened.
 */
function createHomeFolderOpener({ what, ask, isExpected, stat, shell, logWarn }) {
  return async (asked) => {
    let failure;
    try {
      const { path: target } = await ask(asked);
      if (!isExpected(target)) {
        logWarn(`Refused to open a folder that is not the ${what}'s: ${target}`);
        return false;
      }
      failure = stat(target).isDirectory() ? await shell.openPath(target) : "not a folder";
    } catch (error) {
      failure = error.message;
    }
    if (failure) logWarn(`Could not open the ${what}'s folder: ${failure}`);
    return !failure;
  };
}

/** "Open the folder" of the skills (#542): `ask` is `POST /skills/folder`. */
export const createSkillsFolderOpener = ({ dataLocations, ...deps }) =>
  createHomeFolderOpener({
    ...deps,
    what: "skills",
    isExpected: (target) =>
      path.resolve(target) === path.join(path.resolve(dataLocations.erudiHome), "skills"),
  });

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
export const createMemoryFolderOpener = ({ makeFolder, dataLocations, ...deps }) =>
  createHomeFolderOpener({
    ...deps,
    what: "memory",
    ask: (conversationId) => {
      const id = Number(conversationId);
      return makeFolder(Number.isInteger(id) && id > 0 ? `?conversation_id=${id}` : "");
    },
    isExpected: (target) => isMemoryFolder(target, dataLocations),
  });
