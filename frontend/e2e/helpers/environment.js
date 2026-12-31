/**
 * What the suite knows about the app under test, from the environment
 * `scripts/ci/launch_packaged_app.py` hands the command it runs while the app
 * is up: the DevTools port, the backend port, the data root. The mock's
 * control directory comes from the same environment the app was started with
 * (`--e2e`).
 */
import fs from "node:fs";
import path from "node:path";

const REQUIRED = ["ERUDI_E2E_CDP_PORT", "ERUDI_E2E_BACKEND_PORT", "ERUDI_E2E_DATA_ROOT"];

function port(env, name) {
  const text = env[name];
  if (!/^[0-9]+$/.test(text) || Number(text) < 1 || Number(text) > 65535) {
    throw new Error(`${name}=${JSON.stringify(text)} is not a TCP port`);
  }
  return Number(text);
}

/**
 * Which launch of the group's app this is (`ERUDI_E2E_LAUNCH` of
 * `ERUDI_E2E_LAUNCHES`, set by run_e2e_suite.py): a group of two launches
 * runs its specs, quits the app, then runs them again on a second launch on
 * the same data root. One of one without them.
 */
function launchNumbers(env) {
  const launches = env.ERUDI_E2E_LAUNCHES === undefined ? 1 : Number(env.ERUDI_E2E_LAUNCHES);
  const launch = env.ERUDI_E2E_LAUNCH === undefined ? 1 : Number(env.ERUDI_E2E_LAUNCH);
  if (
    !Number.isInteger(launches) ||
    !Number.isInteger(launch) ||
    launch < 1 ||
    launches < 1 ||
    launch > launches
  ) {
    throw new Error(
      `ERUDI_E2E_LAUNCH=${JSON.stringify(env.ERUDI_E2E_LAUNCH)} of ` +
        `ERUDI_E2E_LAUNCHES=${JSON.stringify(env.ERUDI_E2E_LAUNCHES)} is not a launch of the group`
    );
  }
  return { launch, launches };
}

/**
 * @param {object} env - `process.env`.
 * @returns {{cdpUrl: string, backendUrl: string, dataRoot: string, backendLog: string,
 *   appLog: string, controlDir: string | null, allowedErrorsFile: string,
 *   summaryFile: string | null, mcpServer: string[], launch: number, launches: number}}
 */
export function readE2eEnvironment(env) {
  const missing = REQUIRED.filter((name) => !env[name]);
  if (missing.length) {
    throw new Error(
      `${missing.join(", ")} not set: the suite drives a packaged app that ` +
        "scripts/ci/launch_packaged_app.py started (frontend/e2e/README.md)"
    );
  }
  const dataRoot = env.ERUDI_E2E_DATA_ROOT;
  return {
    cdpUrl: `http://127.0.0.1:${port(env, "ERUDI_E2E_CDP_PORT")}`,
    backendUrl: `http://127.0.0.1:${port(env, "ERUDI_E2E_BACKEND_PORT")}`,
    dataRoot,
    // backend/src/launcher/runtime_paths.py under ERUDI_DATA_ROOT: the
    // backend's own log, and the app log main.js writes.
    backendLog: path.join(dataRoot, "logs", "backend.log"),
    appLog: path.join(dataRoot, "logs", "erudi-backend.log"),
    controlDir: env.ERUDI_MOCK_CONTROL_DIR || null,
    // The records the tests allowed (helpers/backendLog.js), for the scan of
    // the whole run at its end (globalTeardown.js).
    allowedErrorsFile: path.join(dataRoot, "e2e-allowed-backend-errors.ndjson"),
    // The job summary the launcher writes to; null on a local run.
    summaryFile: env.ERUDI_E2E_SUMMARY_FILE || null,
    // The command that starts the MCP server double, word by word (mcp.spec.js).
    mcpServer: JSON.parse(env.ERUDI_E2E_MCP_SERVER || "[]"),
    ...launchNumbers(env),
  };
}

const READY_LINE = /Backend reported ready on port (\d+)/g;

/**
 * The backend the app runs now: the port of the last `Backend reported ready
 * on port N` line of the app log, which follows a restart during the run (the
 * inference engine switch respawns the backend, maybe on another port), and
 * the launcher's port (`backendUrl`) while the log names none. A relaunch's
 * lines come after the first launch's, so the last line is this launch's.
 * @param {{appLog: string, backendUrl: string}} e2e
 * @returns {string}
 */
export function currentBackendUrl(e2e) {
  let text = "";
  try {
    text = fs.readFileSync(e2e.appLog, "utf8");
  } catch {
    // No app log yet: the launcher's port is the only one known.
    return e2e.backendUrl;
  }
  const ports = [...text.matchAll(READY_LINE)].map((m) => m[1]);
  return ports.length ? `http://127.0.0.1:${ports.at(-1)}` : e2e.backendUrl;
}
