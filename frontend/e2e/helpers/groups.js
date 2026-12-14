/**
 * The spec groups (`frontend/e2e/groups.json`): each group runs on an app of
 * its own, started on a fresh data root (scripts/ci/run_e2e_suite.py, which
 * also holds the manifest to the spec files on disk). The launcher names the
 * group in `ERUDI_E2E_GROUP`; the config runs exactly its specs.
 */
import path from "node:path";

const escape = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** Playwright's global timeout on a run the runner did not start (a local run). */
export const DEFAULT_GLOBAL_TIMEOUT_MS = 450_000;

/**
 * Playwright's global timeout for the group: `ERUDI_E2E_GLOBAL_TIMEOUT_MS`,
 * which run_e2e_suite.py derives from the group's `budget_seconds` so that
 * Playwright stops and reports before the launcher stops the suite
 * (frontend/e2e/README.md, "Budgets"); `DEFAULT_GLOBAL_TIMEOUT_MS` without it.
 * @param {object} env - `process.env`.
 * @returns {number}
 */
export function globalTimeoutFor(env) {
  const text = env.ERUDI_E2E_GLOBAL_TIMEOUT_MS;
  if (text === undefined) return DEFAULT_GLOBAL_TIMEOUT_MS;
  if (!/^[1-9][0-9]*$/.test(text)) {
    throw new Error(
      `ERUDI_E2E_GLOBAL_TIMEOUT_MS=${JSON.stringify(text)} is not a number of milliseconds`
    );
  }
  return Number(text);
}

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
