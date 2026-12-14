/**
 * What the suite knows about the app under test, from the environment
 * `scripts/ci/launch_packaged_app.py` hands the command it runs while the app
 * is up: the DevTools port, the backend port, the data root. The mock's
 * control directory comes from the same environment the app was started with
 * (`--e2e`).
 */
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
 * @param {object} env - `process.env`.
 * @returns {{cdpUrl: string, backendUrl: string, dataRoot: string, backendLog: string,
 *   appLog: string, controlDir: string | null, hfEndpoint: string | null,
 *   allowedErrorsFile: string,
 *   summaryFile: string | null}}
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
    // The Hugging Face mock every Hub request of the app goes to (--e2e).
    hfEndpoint: env.HF_ENDPOINT || null,
    // The records the tests allowed (helpers/backendLog.js), for the scan of
    // the whole run at its end (globalTeardown.js).
    allowedErrorsFile: path.join(dataRoot, "e2e-allowed-backend-errors.ndjson"),
    // The job summary the launcher writes to; null on a local run.
    summaryFile: env.ERUDI_E2E_SUMMARY_FILE || null,
  };
}
