/**
 * The spec groups (`frontend/e2e/groups.json`): each group runs on an app of
 * its own, started on a fresh data root (scripts/ci/run_e2e_suite.py, which
 * also holds the manifest to the spec files on disk). The launcher names the
 * group in `ERUDI_E2E_GROUP`; the config runs exactly its specs.
 */
import path from "node:path";

const escape = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/**
 * Playwright's `testMatch` for a group: one anchored pattern per spec, a path
 * under the e2e folder. Without a group (a local run), every spec.
 * @param {{groups: object}} manifest
 * @param {string | undefined} group
 * @param {string} e2eDir - the absolute e2e folder.
 * @returns {RegExp[] | string}
 */
export function testMatchFor(manifest, group, e2eDir) {
  if (!group) return "**/*.spec.js";
  const entry = manifest.groups[group];
  if (!entry) throw new Error(`end-to-end group "${group}" is not in groups.json`);
  return entry.specs.map(
    (spec) => new RegExp(`^${escape(path.join(e2eDir, ...spec.split("/")))}$`)
  );
}
