// The app log, main's own file in Erudi's log folder, beside backend.log
// (utils/dataLocations.js).
//
// Main writes it before the backend runs, and when the backend never starts at
// all, so main creates the folder and marks it as Erudi's
// (utils/folderOwnership.js): Clear All Data then deletes it, log included.

import fs from "node:fs";
import path from "node:path";
import { claimFolder } from "./folderOwnership";

/**
 * @param {object} options
 * @param {string} options.file The app log.
 * @param {string|null} options.instanceRoot Under an ERUDI_DATA_ROOT, a folder
 *   that was already there is the user's and is never marked.
 * @returns {{prepare: () => void, append: (text: string) => void}} `prepare`
 *   creates and marks the folder; `append` writes, preparing the folder again
 *   when it was deleted meanwhile (the start that finishes a Clear All Data).
 *   Both throw when the file system refuses.
 */
export function createAppLog({ file, instanceRoot }) {
  const prepare = () => {
    claimFolder(path.dirname(file), { namespaced: !instanceRoot });
  };
  return {
    prepare,
    append(text) {
      try {
        fs.appendFileSync(file, text);
      } catch (error) {
        if (error.code !== "ENOENT") throw error;
        prepare();
        fs.appendFileSync(file, text);
      }
    },
  };
}
