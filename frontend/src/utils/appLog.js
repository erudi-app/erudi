// The app log, main's own file in Erudi's log folder, beside backend.log
// (utils/dataLocations.js).
//
// Main writes it before the backend runs, and when the backend never starts at
// all, so main creates the folder and marks it as Erudi's
// (utils/folderOwnership.js): Clear All Data then deletes it, log included.
// A folder that cannot be created or written stops the backend too: the log
// then goes to the temporary folder, so that start still leaves a trace.

import fs from "node:fs";
import path from "node:path";
import { claimFolder } from "./folderOwnership";

/**
 * @param {object} options
 * @param {string} options.file The app log, in Erudi's log folder.
 * @param {string} options.fallbackDir The temporary folder.
 * @param {string|null} options.instanceRoot Under an ERUDI_DATA_ROOT, a folder
 *   that was already there is the user's and is never marked.
 */
export function createAppLog({ file, fallbackDir, instanceRoot }) {
  let used = file;
  // What this launch wrote, kept until `settle`.
  let launch = [];
  // Never the temporary folder: it is not Erudi's to mark.
  const claim = () => {
    if (used === file) claimFolder(path.dirname(file), { namespaced: !instanceRoot });
  };

  return {
    /** Why the log is not in Erudi's folder, or null. */
    folderError: null,

    /**
     * Create and mark the folder.
     * @returns {string} The file this launch writes.
     */
    prepare() {
      try {
        claim();
        fs.appendFileSync(used, "");
      } catch (error) {
        this.folderError = error;
        used = path.join(fallbackDir, path.basename(file));
      }
      return used;
    },

    /** Throws when the file system refuses. */
    append(text) {
      launch?.push(text);
      try {
        fs.appendFileSync(used, text);
      } catch (error) {
        if (error.code !== "ENOENT") throw error;
        // Deleted under the app: the start that finishes a Clear All Data.
        claim();
        fs.appendFileSync(used, text);
      }
    },

    /**
     * Once nothing deletes anything any more: write back what this launch had
     * logged, and its version file, if the clear it finished took them.
     * @param {string} versionFile
     * @param {string|null} version The version that file records, or null.
     */
    settle(versionFile, version) {
      const lines = launch;
      launch = null;
      if (!lines?.length) return;
      let content = "";
      try {
        content = fs.readFileSync(used, "utf8");
      } catch (error) {
        if (error.code !== "ENOENT") throw error;
      }
      if (!content.includes(lines[0])) {
        claim();
        fs.writeFileSync(used, lines.join(""));
      }
      if (version && !fs.existsSync(versionFile)) fs.writeFileSync(versionFile, version);
    },
  };
}
