/**
 * The backend's own log (`<data root>/logs/backend.log`, the file format of
 * `backend/src/core/logging.py`): every record starts with `[LEVEL] ` at the
 * start of a line, and a traceback follows its record on the next lines.
 *
 * Each test fails on an ERROR or CRITICAL record written while it ran unless
 * one of its allowlist entries matches the record's message
 * (`test.use({ allowedBackendErrors: [...] })`, fixtures.js).
 */
import fs from "node:fs";

const RECORD_START = /^\[(DEBUG|INFO|WARNING|ERROR|CRITICAL)\] /;
// `[LEVEL] <time> [<request id>] - <logger> - <file>:<line> - <message>`
const MESSAGE = /^\[[A-Z]+\] \S+ \[[^\]]*\] - \S+ - \S+ - (.*)$/;

/**
 * The one ERROR a hold that is never released leaves: the mock cuts the
 * connection after 90 s and the turn ends in error
 * (tools/inference-mock/README.md, "Holds and the control directory"). A spec
 * that lets a hold expire allowlists it.
 */
export const HOLD_TIMEOUT_ERROR = /^Agent streaming failed: llm=\S+ \(.*\), thread_id=\S+$/;

/**
 * @param {string} text
 * @returns {Array<{level: string, message: string, text: string}>}
 */
export function parseLogRecords(text) {
  const records = [];
  for (const line of text.split(/\r?\n/)) {
    const start = RECORD_START.exec(line);
    if (start) {
      const message = MESSAGE.exec(line);
      records.push({ level: start[1], message: message ? message[1] : line, text: line });
    } else if (records.length && line) {
      records[records.length - 1].text += `\n${line}`;
    }
  }
  return records;
}

/**
 * The ERROR and CRITICAL records whose message no allowlist entry matches.
 * @param {Array<{level: string, message: string}>} records
 * @param {RegExp[]} [allowlist]
 */
export function unexpectedErrors(records, allowlist = []) {
  return records.filter(
    (r) =>
      (r.level === "ERROR" || r.level === "CRITICAL") &&
      !allowlist.some((pattern) => pattern.test(r.message))
  );
}

export class BackendLog {
  /** @param {string} file */
  constructor(file) {
    this.file = file;
  }

  /** The current end of the file: what a test writes comes after it. */
  mark() {
    try {
      return fs.statSync(this.file).size;
    } catch {
      // Not written yet: everything to come is after the mark.
      return 0;
    }
  }

  /** The text written since `mark`; all of it when the file rotated (shrank). */
  textSince(mark) {
    let buffer;
    try {
      buffer = fs.readFileSync(this.file);
    } catch {
      // No log yet: nothing was written.
      return "";
    }
    return buffer.subarray(buffer.length >= mark ? mark : 0).toString("utf8");
  }

  /** @param {number} mark @param {RegExp[]} [allowlist] */
  errorsSince(mark, allowlist = []) {
    return unexpectedErrors(parseLogRecords(this.textSince(mark)), allowlist);
  }
}
