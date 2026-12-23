/**
 * The backend's own log (`<data root>/logs/backend.log`, the file format of
 * `backend/src/core/logging.py`): every record starts with `[LEVEL] ` at the
 * start of a line, and a traceback follows its record on the next lines. The
 * file rotates at 10 MB into `backend.log.1` ... `backend.log.10`; this module
 * reads them as one stream, oldest first, so a position in it survives a
 * rotation (a run never writes the 110 MB that would drop the oldest backup).
 *
 * The ERROR check has three parts:
 * - each test answers for the ERROR and CRITICAL records written since the
 *   previous test settled (`LogCursor`), the first test for those since the run
 *   started, unless one of its allowlist entries matches
 *   (`test.use({ allowedBackendErrors: [...] })`, fixtures.js);
 * - the records a test allowed go to a registry in the data root;
 * - at the end of the run, every ERROR or CRITICAL record of the whole log that
 *   no test allowed fails the run (globalTeardown.js): the boot, the time
 *   between tests and after the last one included.
 */
import fs from "node:fs";
import path from "node:path";

const RECORD_START = /^\[(DEBUG|INFO|WARNING|ERROR|CRITICAL)\] /;
// `[LEVEL] <time> [<request id>] - <logger> - <file>:<line> - <message>`
const MESSAGE = /^\[[A-Z]+\] \S+ \[[^\]]*\] - \S+ - \S+ - (.*)$/;
const TURN_FAILURE_MESSAGE = /^Agent streaming failed: llm=\S+ \(.*\), thread_id=(\S+)$/;

/**
 * The allowlist entry for the one ERROR a hold that is never released leaves:
 * the mock cuts the connection after 90 s, the turn ends in error, and the
 * backend logs `Agent streaming failed: llm=<id> (<name>), thread_id=<id>` with
 * the cut's traceback (tools/inference-mock/README.md, "Holds and the control
 * directory"): `httpx.ReadError` when the client reads the reset,
 * `httpx.RemoteProtocolError` when it reads the stream ended before its last
 * chunk (which of the two depends on the OS and the moment). It matches that
 * record for the held conversation only, and only with one of those
 * tracebacks: a stream that fails another way, or a child that died (its
 * record carries the crash after the thread id), stays an error.
 * @param {{threadId: string | number}} args - the held turn's conversation id.
 * @returns {(record: {message: string, text: string}) => boolean}
 */
export function holdTimeoutError({ threadId } = {}) {
  return turnFailure("holdTimeoutError", threadId, [/httpx\.(ReadError|RemoteProtocolError)\b/]);
}

/**
 * The allowlist entry for the one ERROR `[MOCK:error=oom]` leaves: the child
 * answers HTTP 500 `out of memory` before any stream (the real servers have
 * no such answer), the turn ends in error, and the backend logs
 * `Agent streaming failed: llm=<id> (<name>), thread_id=<id>` with an
 * `openai.InternalServerError` traceback naming that answer. It matches that
 * record for the given conversation only: a cut connection, another 500 or a
 * child that died stays an error.
 * @param {{threadId: string | number}} args - the failed turn's conversation id.
 * @returns {(record: {message: string, text: string}) => boolean}
 */
export function childOutOfMemoryError({ threadId } = {}) {
  return turnFailure("childOutOfMemoryError", threadId, [
    /openai\.InternalServerError/,
    /out of memory/,
  ]);
}

/** A failed turn's record for one conversation, its traceback matching every pattern. */
function turnFailure(name, threadId, tracebackPatterns) {
  if (threadId === undefined || threadId === null || threadId === "") {
    throw new Error(`${name} needs the threadId (conversation id) of the failed turn`);
  }
  return (record) => {
    const match = TURN_FAILURE_MESSAGE.exec(record.message);
    return (
      Boolean(match) &&
      match[1] === String(threadId) &&
      tracebackPatterns.every((pattern) => pattern.test(record.text))
    );
  };
}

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

const isError = (r) => r.level === "ERROR" || r.level === "CRITICAL";

/** An allowlist entry: a RegExp over the message, or a function of the record. */
function allows(entry, record) {
  return typeof entry === "function" ? entry(record) : entry.test(record.message);
}

/**
 * The ERROR and CRITICAL records no allowlist entry matches.
 * @param {Array<{level: string, message: string, text: string}>} records
 * @param {Array<RegExp | ((record: object) => boolean)>} [allowlist]
 */
export function unexpectedErrors(records, allowlist = []) {
  return records.filter((r) => isError(r) && !allowlist.some((entry) => allows(entry, r)));
}

/** A record's first line: its identity in the registry of allowed records. */
const firstLine = (record) => record.text.split("\n")[0];

// A URL on a Hugging Face host (the Hub, hf.co, their CDNs). Under --e2e every
// Hub request goes to the Hugging Face mock on 127.0.0.1: one of these in the
// backend log is a request that tried to leave for the real Hub.
const HUB_URL =
  /https?:\/\/(?:[a-z0-9-]+\.)*(?:huggingface\.co|hf\.co)(?::\d+)?(?:[/?][^\s"'<>),;]*)?/gi;

/**
 * The Hugging Face URLs in `text`, in order.
 * @param {string} text
 * @returns {string[]}
 */
export function hubUrls(text) {
  return text.match(HUB_URL) || [];
}

export class BackendLog {
  /** @param {string} file - `backend.log`; its backups sit beside it. */
  constructor(file) {
    this.file = file;
  }

  /** The current files, oldest first: `backend.log.N` ... `backend.log.1`, `backend.log`. */
  files() {
    const base = path.basename(this.file);
    let names;
    try {
      names = fs.readdirSync(path.dirname(this.file));
    } catch {
      // No log folder yet: nothing was written.
      return [];
    }
    const backups = names
      .map((name) => /^(\d+)$/.exec(name.startsWith(`${base}.`) ? name.slice(base.length + 1) : ""))
      .filter(Boolean)
      .map((m) => Number(m[1]))
      .sort((a, b) => b - a)
      .map((n) => `${this.file}.${n}`);
    return [...backups, ...(names.includes(base) ? [this.file] : [])];
  }

  /** The whole log, backups included, as one buffer. */
  read() {
    const parts = [];
    for (const file of this.files()) {
      try {
        parts.push(fs.readFileSync(file));
      } catch {
        // Rotated away between the listing and the read: the next read has it.
      }
    }
    return Buffer.concat(parts);
  }

  /** The current end of the log: what is written next comes after it. */
  mark() {
    return this.read().length;
  }

  /**
   * The text written since `mark`, its line ends read as LF: the backend's log
   * handler writes in text mode, CRLF on Windows, and a pattern anchored at a
   * line's end must read the same text on every OS. `mark` stays a byte
   * offset of the file as written.
   */
  textSince(mark) {
    return this.read().subarray(mark).toString("utf8").replace(/\r\n/g, "\n");
  }

  /** @param {number} mark @param {Array} [allowlist] */
  errorsSince(mark, allowlist = []) {
    return unexpectedErrors(parseLogRecords(this.textSince(mark)), allowlist);
  }
}

/**
 * Hands each test the part of the log written since the previous test settled
 * (the first test: since the cursor was made, at the start of the run).
 */
export class LogCursor {
  /** @param {BackendLog} log */
  constructor(log) {
    this.log = log;
    this.position = log.mark();
  }

  /**
   * The errors of the window, split by the allowlist; the next window starts
   * where this one ends.
   * @param {Array} [allowlist]
   * @returns {{unexpected: object[], allowed: object[]}}
   */
  settle(allowlist = []) {
    const buffer = this.log.read();
    const text = buffer.subarray(this.position).toString("utf8").replace(/\r\n/g, "\n");
    const errors = parseLogRecords(text).filter(isError);
    this.position = buffer.length;
    const unexpected = unexpectedErrors(errors, allowlist);
    return { unexpected, allowed: errors.filter((r) => !unexpected.includes(r)) };
  }
}

/** Append the records a test allowed to the run's registry (one JSON line each). */
export function recordAllowedErrors(registry, records) {
  if (!records.length) return;
  fs.appendFileSync(registry, records.map((r) => JSON.stringify(firstLine(r)) + "\n").join(""));
}

/** @returns {Set<string>} the first lines of the records the tests allowed. */
export function readAllowedErrors(registry) {
  let text;
  try {
    text = fs.readFileSync(registry, "utf8");
  } catch {
    // No registry: no test allowed anything.
    return new Set();
  }
  return new Set(
    text
      .split("\n")
      .filter((l) => l.trim())
      .map((l) => JSON.parse(l))
  );
}

/** The ERROR and CRITICAL records of the whole log that no test allowed. */
export function unattributedErrors(log, allowed) {
  return parseLogRecords(log.textSince(0)).filter((r) => isError(r) && !allowed.has(firstLine(r)));
}
