import { afterEach, beforeEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { BackendLog, HOLD_TIMEOUT_ERROR, parseLogRecords, unexpectedErrors } from "./backendLog";

// The file format of backend/src/core/logging.py (FILE_LOG_FORMAT).
const line = (level, message) =>
  `[${level}] 2026-12-13T10:00:00.000Z [-] - src.x - x.py:1 - ${message}`;

const HOLD_EXPIRED = [
  line("ERROR", "Agent streaming failed: llm=3 (Erudi Fixture), thread_id=12"),
  "Traceback (most recent call last):",
  '  File "chat_model.py", line 1, in astream',
  "httpx.ReadError",
].join("\n");

describe("parseLogRecords", () => {
  it("keeps a traceback with the record it belongs to", () => {
    const text = [line("INFO", "boot"), HOLD_EXPIRED, line("WARNING", "slow")].join("\n") + "\n";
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
      [
        line("ERROR", "boom"),
        line("CRITICAL", "worse"),
        line("WARNING", "fine"),
        HOLD_EXPIRED,
      ].join("\n")
    );
    expect(unexpectedErrors(records).map((r) => r.message)).toEqual([
      "boom",
      "worse",
      "Agent streaming failed: llm=3 (Erudi Fixture), thread_id=12",
    ]);
    expect(unexpectedErrors(records, [HOLD_TIMEOUT_ERROR, /^boom$/]).map((r) => r.level)).toEqual([
      "CRITICAL",
    ]);
  });

  it("allowlists exactly the line a hold that expires leaves (inference mock README)", () => {
    expect(HOLD_TIMEOUT_ERROR.test("Agent streaming failed: llm=7 (Qwen 0.5B), thread_id=42")).toBe(
      true
    );
    expect(HOLD_TIMEOUT_ERROR.test("Agent streaming failed: something else")).toBe(false);
    expect(HOLD_TIMEOUT_ERROR.test("Title generation failed: llm=7 (x), thread_id=42")).toBe(false);
  });
});

describe("BackendLog", () => {
  let dir;
  beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), "erudi-log-"));
  });
  afterEach(() => {
    fs.rmSync(dir, { recursive: true, force: true });
  });

  it("reads only what was written after a mark", () => {
    const file = path.join(dir, "backend.log");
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
    expect(log.textSince(mark)).toContain("during");
  });

  it("reads an absent log as empty", () => {
    const log = new BackendLog(path.join(dir, "missing.log"));
    expect(log.mark()).toBe(0);
    expect(log.errorsSince(0)).toEqual([]);
  });

  it("starts over when the file rotated under the mark", () => {
    const file = path.join(dir, "backend.log");
    fs.writeFileSync(file, line("INFO", "x".repeat(500)) + "\n");
    const log = new BackendLog(file);
    const mark = log.mark();
    fs.writeFileSync(file, line("ERROR", "after rotation") + "\n");
    expect(log.errorsSince(mark).map((r) => r.message)).toEqual(["after rotation"]);
  });
});
