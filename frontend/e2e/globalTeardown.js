/**
 * The end of a run: every ERROR or CRITICAL record of the backend's whole log
 * (backups included) that no test allowed fails the run. The per-test check
 * (fixtures.js) covers what each test answers for; this one also covers the
 * boot and what was written after the last test settled.
 */
import fs from "node:fs";
import { BackendLog, readAllowedErrors, unattributedErrors } from "./helpers/backendLog";
import { readE2eEnvironment } from "./helpers/environment";

/** @param {object} env - `process.env`. Throws when the log holds an unallowed error. */
export function checkWholeRun(env) {
  if (!env.ERUDI_E2E_DATA_ROOT) return; // not under the launcher: no app, no log
  const e2e = readE2eEnvironment(env);
  const errors = unattributedErrors(
    new BackendLog(e2e.backendLog),
    readAllowedErrors(e2e.allowedErrorsFile)
  );
  if (!errors.length) return;
  const firstLines = errors.map((r) => r.text.split("\n")[0]);
  if (e2e.summaryFile) {
    fs.appendFileSync(
      e2e.summaryFile,
      "\nERROR records in backend.log that no test allowed:\n\n" +
        firstLines.map((l) => `- \`${l.replace(/`/g, "'")}\``).join("\n") +
        "\n"
    );
  }
  throw new Error(
    `backend.log holds ${errors.length} ERROR record(s) no test allowed:\n` +
      errors.map((r) => r.text).join("\n\n")
  );
}

export default async function globalTeardown() {
  checkWholeRun(process.env);
}
