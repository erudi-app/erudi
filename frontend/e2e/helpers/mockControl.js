/**
 * The test side of the inference mock's control directory
 * (`ERUDI_MOCK_CONTROL_DIR`, tools/inference-mock/README.md):
 *
 * 1. the mock writes `held-<token>` ({pid, token, request}) when a turn reaches
 *    a hold; `waitForHold` answers it once its `request` is one no earlier
 *    call answered for that token (a regenerate replays the token with a new
 *    id). The answered ids are kept here for the whole run, per token, so a
 *    spec cannot mistake an old hold for the new one;
 * 2. the test sends what it needs while the turn is held, and waits for the app
 *    to mirror each message (the spec's own check);
 * 3. `releaseHold` writes `release-<token>`, which the mock consumes.
 *
 * `readJournal` reads what every mock process recorded (spawn, requests,
 * holds), the source a spec asserts the model's requests on.
 */
import fs from "node:fs";
import path from "node:path";
import { pollUntil } from "./poll";

const TOKEN = /^[A-Za-z0-9_-]+$/;
// The mock retries a rename or a delete refused while the other side has the
// file open (Windows) 40 times 25 ms; so does this side.
const FILE_RETRY_ATTEMPTS = 40;
const FILE_RETRY_DELAY_MS = 25;

function checkToken(token) {
  if (!TOKEN.test(token))
    throw new Error(`hold token ${JSON.stringify(token)} is not [A-Za-z0-9_-]+`);
}

function checkDir(controlDir) {
  if (!controlDir) {
    throw new Error("no control directory: the app was not started with ERUDI_MOCK_CONTROL_DIR");
  }
}

// The request ids each token's holds were answered with, for the whole run (a
// worker runs one group's specs against one app).
const answered = new Map();

/**
 * Wait for a hold on `token` that no earlier call answered.
 * @param {string} controlDir
 * @param {string} token
 * @param {{timeoutMs?: number, intervalMs?: number}} [options]
 * @returns {Promise<{pid: number, token: string, request: string}>}
 */
export async function waitForHold(controlDir, token, { timeoutMs = 60000, intervalMs = 100 } = {}) {
  checkToken(token);
  checkDir(controlDir);
  if (!answered.has(token)) answered.set(token, new Set());
  const seen = answered.get(token);
  const file = path.join(controlDir, `held-${token}`);
  const held = await pollUntil(
    () => {
      let hold;
      try {
        hold = JSON.parse(fs.readFileSync(file, "utf8"));
      } catch {
        // Not there yet, or being replaced on Windows: the next poll reads it.
        return null;
      }
      return hold && !seen.has(hold.request) ? hold : null;
    },
    { timeoutMs, intervalMs, what: `${file} with a request no earlier wait answered` }
  );
  seen.add(held.request);
  return held;
}

/**
 * Let the hold on `token` go: `release-<token>`, written whole (a temporary
 * file renamed onto it).
 * @param {string} controlDir
 * @param {string} token
 */
export function releaseHold(controlDir, token) {
  checkToken(token);
  checkDir(controlDir);
  const target = path.join(controlDir, `release-${token}`);
  const partial = path.join(controlDir, `.release-${token}.${process.pid}`);
  fs.writeFileSync(partial, token);
  for (let attempt = 1; ; attempt += 1) {
    try {
      fs.renameSync(partial, target);
      return;
    } catch (error) {
      if (!["EPERM", "EBUSY", "EACCES"].includes(error.code) || attempt >= FILE_RETRY_ATTEMPTS) {
        throw error;
      }
      // Synchronous on purpose: a release is one rename, retried briefly.
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, FILE_RETRY_DELAY_MS);
    }
  }
}

/**
 * Every record of every `journal-*.ndjson` in the directory, in time order. A
 * last line the mock is still writing is skipped.
 * @param {string} controlDir
 * @returns {object[]}
 */
export function readJournal(controlDir) {
  let names;
  try {
    names = fs.readdirSync(controlDir);
  } catch {
    // No directory: no mock has run.
    return [];
  }
  const records = [];
  for (const name of names.filter((n) => /^journal-.*\.ndjson$/.test(n)).sort()) {
    const text = fs.readFileSync(path.join(controlDir, name), "utf8");
    for (const line of text.split("\n")) {
      try {
        if (line.trim()) records.push(JSON.parse(line));
      } catch {
        // The line the mock is still writing: read again on the next call.
      }
    }
  }
  return records.sort((a, b) => a.t - b.t);
}
