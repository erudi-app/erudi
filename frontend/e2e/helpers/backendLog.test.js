import { afterEach, beforeEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  BackendLog,
  LogCursor,
  childOutOfMemoryError,
  holdTimeoutError,
  parseLogRecords,
  readAllowedErrors,
  recordAllowedErrors,
  unattributedErrors,
  unexpectedErrors,
  hubUrls,
} from "./backendLog";

// The file format of backend/src/core/logging.py (FILE_LOG_FORMAT).
const line = (level, message, at = "10:00:00.000") =>
  `[${level}] 2026-12-13T${at}Z [-] - src.x - x.py:1 - ${message}`;

const holdExpired = (threadId, exception = "httpx.ReadError") =>
  [
    line("ERROR", `Agent streaming failed: llm=3 (Erudi Fixture), thread_id=${threadId}`),
    "Traceback (most recent call last):",
    '  File "chat_model.py", line 1, in astream',
    exception,
  ].join("\n");

describe("parseLogRecords", () => {
  it("keeps a traceback with the record it belongs to", () => {
    const text = [line("INFO", "boot"), holdExpired(12), line("WARNING", "slow")].join("\n") + "\n";
    const records = parseLogRecords(text);
    expect(records.map((r) => r.level)).toEqual(["INFO", "ERROR", "WARNING"]);
    expect(records[1].message).toBe("Agent streaming failed: llm=3 (Erudi Fixture), thread_id=12");
    expect(records[1].text).toContain("httpx.ReadError");
    expect(records[2].text).not.toContain("Traceback");
  });

  it("ignores text before the first record", () => {
    expect(parseLogRecords("stray\n" + line("ERROR", "x"))).toHaveLength(1);
  });
});

describe("unexpectedErrors", () => {
  it("returns the ERROR and CRITICAL records no allowlist entry matches", () => {
    const records = parseLogRecords(
      [line("ERROR", "boom"), line("CRITICAL", "worse"), line("WARNING", "fine")].join("\n")
    );
    expect(unexpectedErrors(records).map((r) => r.message)).toEqual(["boom", "worse"]);
    // A RegExp is matched against the message, a function gets the record.
    expect(unexpectedErrors(records, [/^boom$/]).map((r) => r.level)).toEqual(["CRITICAL"]);
    expect(
      unexpectedErrors(records, [(r) => r.level === "CRITICAL"]).map((r) => r.message)
    ).toEqual(["boom"]);
  });
});

describe("holdTimeoutError", () => {
  const records = (text) => parseLogRecords(text);

  it("allows the line an expired hold leaves, for its own conversation only", () => {
    const allow = holdTimeoutError({ threadId: 12 });
    expect(unexpectedErrors(records(holdExpired(12)), [allow])).toEqual([]);
    expect(unexpectedErrors(records(holdExpired(13)), [allow])).toHaveLength(1);
  });

  it("allows the cut whether the client read a reset or an early end of the stream", () => {
    // A reset gives httpx.ReadError; a connection closed before the chunked
    // body's last chunk gives httpx.RemoteProtocolError (the mock's own tests
    // accept both).
    const allow = holdTimeoutError({ threadId: 12 });
    for (const exception of [
      "httpx.ReadError",
      "httpx.RemoteProtocolError: peer closed connection without sending complete message body",
    ]) {
      expect(unexpectedErrors(records(holdExpired(12, exception)), [allow])).toEqual([]);
    }
    expect(
      unexpectedErrors(records(holdExpired(13, "httpx.RemoteProtocolError")), [allow])
    ).toHaveLength(1);
  });

  it("needs the cut connection's traceback: another stream failure stays an error", () => {
    const allow = holdTimeoutError({ threadId: 12 });
    expect(
      unexpectedErrors(records(holdExpired(12, "ValueError: bad chunk")), [allow])
    ).toHaveLength(1);
  });

  it("does not cover a child that died (the record then carries its crash)", () => {
    const died = holdExpired(12).replace("thread_id=12", "thread_id=12; inference child exited 9");
    expect(unexpectedErrors(records(died), [holdTimeoutError({ threadId: 12 })])).toHaveLength(1);
  });

  it("needs the conversation", () => {
    expect(() => holdTimeoutError({})).toThrow(/threadId/);
  });
});

describe("childOutOfMemoryError", () => {
  const records = (text) => parseLogRecords(text);
  // What `[MOCK:error=oom]` leaves: the child answers HTTP 500 `out of memory`
  // before any stream, and the client raises it.
  const oom = (threadId, exception = OOM_EXCEPTION) => holdExpired(threadId, exception);
  const OOM_EXCEPTION =
    "openai.InternalServerError: Error code: 500 - {'error': {'code': 500, " +
    "'message': 'out of memory', 'type': 'server_error'}}";

  it("allows the line the child's out-of-memory answer leaves, for its own conversation only", () => {
    const allow = childOutOfMemoryError({ threadId: 12 });
    expect(unexpectedErrors(records(oom(12)), [allow])).toEqual([]);
    expect(unexpectedErrors(records(oom(13)), [allow])).toHaveLength(1);
  });

  it("needs that answer in the traceback: a cut connection or another 500 stays an error", () => {
    const allow = childOutOfMemoryError({ threadId: 12 });
    expect(unexpectedErrors(records(oom(12, "httpx.ReadError")), [allow])).toHaveLength(1);
    const other = OOM_EXCEPTION.replace("out of memory", "slot unavailable");
    expect(unexpectedErrors(records(oom(12, other)), [allow])).toHaveLength(1);
  });

  it("does not cover a child that died", () => {
    const died = oom(12).replace("thread_id=12", "thread_id=12; inference child exited 9");
    expect(unexpectedErrors(records(died), [childOutOfMemoryError({ threadId: 12 })])).toHaveLength(
      1
    );
  });

  it("needs the conversation", () => {
    expect(() => childOutOfMemoryError({})).toThrow(/threadId/);
  });
});

describe("BackendLog", () => {
  let dir;
  let file;
  beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), "erudi-log-"));
    file = path.join(dir, "backend.log");
  });
  afterEach(() => {
    fs.rmSync(dir, { recursive: true, force: true });
  });

  it("reads only what was written after a mark", () => {
    fs.writeFileSync(file, line("ERROR", "before the test") + "\n");
    const log = new BackendLog(file);
    const mark = log.mark();
    fs.appendFileSync(
      file,
      line("INFO", "during") + "\n" + line("ERROR", "during the test") + "\n"
    );
    expect(log.errorsSince(mark).map((r) => r.message)).toEqual(["during the test"]);
    expect(log.errorsSince(0).map((r) => r.message)).toEqual([
      "before the test",
      "during the test",
    ]);
  });

  it("reads a log written with CRLF line ends (Windows) as LF lines", () => {
    // The backend's log handler writes in text mode: CRLF on Windows. Every
    // line-anchored pattern of the specs must read the same text everywhere.
    fs.writeFileSync(file, line("INFO", "Idle unload delay: 15 min") + "\r\n");
    const log = new BackendLog(file);
    const text = log.textSince(0);
    expect(text).not.toContain("\r");
    expect(text).toMatch(/Idle unload delay: 15 min$/m);
    // Marks stay byte offsets of the file as written.
    const mark = log.mark();
    fs.appendFileSync(file, line("ERROR", "after") + "\r\n");
    expect(log.textSince(mark)).toBe(line("ERROR", "after") + "\n");
    expect(log.errorsSince(mark).map((r) => r.message)).toEqual(["after"]);
  });

  it("reads an absent log as empty", () => {
    const log = new BackendLog(path.join(dir, "missing.log"));
    expect(log.mark()).toBe(0);
    expect(log.errorsSince(0)).toEqual([]);
  });

  it("follows the rotation: what moved to backend.log.N after the mark is still read", () => {
    // RotatingFileHandler: backend.log.1 -> .2, backend.log -> .1, a new backend.log.
    fs.writeFileSync(file, line("ERROR", "old") + "\n");
    const log = new BackendLog(file);
    const mark = log.mark();
    fs.appendFileSync(file, line("ERROR", "before the rotation") + "\n");
    fs.renameSync(file, `${file}.1`);
    fs.writeFileSync(file, line("ERROR", "after the first rotation") + "\n");
    fs.renameSync(`${file}.1`, `${file}.2`);
    fs.renameSync(file, `${file}.1`);
    fs.writeFileSync(file, line("ERROR", "after the second rotation") + "\n");
    expect(log.errorsSince(mark).map((r) => r.message)).toEqual([
      "before the rotation",
      "after the first rotation",
      "after the second rotation",
    ]);
  });

  it("orders the backups numerically, oldest first", () => {
    for (const n of [10, 9, 2, 1]) fs.writeFileSync(`${file}.${n}`, line("ERROR", `b${n}`) + "\n");
    fs.writeFileSync(file, line("ERROR", "current") + "\n");
    expect(new BackendLog(file).errorsSince(0).map((r) => r.message)).toEqual([
      "b10",
      "b9",
      "b2",
      "b1",
      "current",
    ]);
  });
});

describe("LogCursor", () => {
  let dir;
  let file;
  beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), "erudi-cursor-"));
    file = path.join(dir, "backend.log");
    fs.writeFileSync(file, "");
  });
  afterEach(() => {
    fs.rmSync(dir, { recursive: true, force: true });
  });

  it("gives each test the window since the previous test settled", () => {
    const cursor = new LogCursor(new BackendLog(file));
    fs.appendFileSync(file, line("ERROR", "first test") + "\n");
    expect(cursor.settle().unexpected.map((r) => r.message)).toEqual(["first test"]);
    // Written between two tests: the next test answers for it.
    fs.appendFileSync(file, line("ERROR", "between the tests") + "\n");
    fs.appendFileSync(file, line("ERROR", "second test") + "\n");
    expect(cursor.settle().unexpected.map((r) => r.message)).toEqual([
      "between the tests",
      "second test",
    ]);
    expect(cursor.settle().unexpected).toEqual([]);
  });

  it("starts where the run started, not where the test started", () => {
    fs.appendFileSync(file, line("ERROR", "before the run") + "\n");
    const cursor = new LogCursor(new BackendLog(file));
    fs.appendFileSync(file, line("ERROR", "before the first test") + "\n");
    expect(cursor.settle().unexpected.map((r) => r.message)).toEqual(["before the first test"]);
  });

  it("splits what the test allowed from what it did not", () => {
    const cursor = new LogCursor(new BackendLog(file));
    fs.appendFileSync(file, holdExpired(7) + "\n" + line("ERROR", "boom") + "\n");
    const { unexpected, allowed } = cursor.settle([holdTimeoutError({ threadId: 7 })]);
    expect(unexpected.map((r) => r.message)).toEqual(["boom"]);
    expect(allowed.map((r) => r.message)).toEqual([
      "Agent streaming failed: llm=3 (Erudi Fixture), thread_id=7",
    ]);
  });
});

describe("the whole-run scan", () => {
  let dir;
  beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), "erudi-scan-"));
  });
  afterEach(() => {
    fs.rmSync(dir, { recursive: true, force: true });
  });

  it("reports every ERROR no test allowed, wherever it was written", () => {
    const file = path.join(dir, "backend.log");
    const registry = path.join(dir, "allowed.ndjson");
    fs.writeFileSync(file, line("ERROR", "at boot", "09:00:00.000") + "\n");
    const log = new BackendLog(file);
    const cursor = new LogCursor(log); // the run starts after the boot
    fs.appendFileSync(file, holdExpired(7) + "\n");
    const allowed = cursor.settle([holdTimeoutError({ threadId: 7 })]).allowed;
    fs.appendFileSync(file, line("ERROR", "at the end") + "\n");
    recordAllowedErrors(registry, allowed);
    expect(readAllowedErrors(registry).size).toBe(1);
    expect(unattributedErrors(log, readAllowedErrors(registry)).map((r) => r.message)).toEqual([
      "at boot",
      "at the end",
    ]);
  });

  it("reads an absent registry as nothing allowed", () => {
    expect(readAllowedErrors(path.join(dir, "missing.ndjson")).size).toBe(0);
  });
});

describe("hubUrls", () => {
  it("finds the URLs of a Hugging Face host, never the mock's", () => {
    const text = [
      "GET https://huggingface.co/api/models?search=x failed",
      "see http://hf.co/a and https://us.aws.cdn.hf.co/xet-bridge-us/1?sig=2,",
      "the mock: http://127.0.0.1:5000/api/models; the word huggingface.co alone",
    ].join("\n");
    expect(hubUrls(text)).toEqual([
      "https://huggingface.co/api/models?search=x",
      "http://hf.co/a",
      "https://us.aws.cdn.hf.co/xet-bridge-us/1?sig=2",
    ]);
  });
});
