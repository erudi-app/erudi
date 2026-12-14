import { afterEach, beforeEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { checkWholeRun } from "./globalTeardown";

const line = (level, message) =>
  `[${level}] 2026-12-13T10:00:00.000Z [-] - src.x - x.py:1 - ${message}`;

let root;
let summary;
beforeEach(() => {
  root = fs.mkdtempSync(path.join(os.tmpdir(), "erudi-teardown-"));
  fs.mkdirSync(path.join(root, "logs"));
  summary = path.join(root, "summary.md");
  fs.writeFileSync(summary, "");
});
afterEach(() => {
  fs.rmSync(root, { recursive: true, force: true });
});

const env = () => ({
  ERUDI_E2E_CDP_PORT: "1",
  ERUDI_E2E_BACKEND_PORT: "2",
  ERUDI_E2E_DATA_ROOT: root,
  ERUDI_E2E_SUMMARY_FILE: summary,
});

describe("checkWholeRun", () => {
  it("fails the run on an ERROR no test allowed, and says so in the summary", () => {
    fs.writeFileSync(
      path.join(root, "logs", "backend.log"),
      [line("INFO", "ok"), line("ERROR", "after the last test")].join("\n") + "\n"
    );
    expect(() => checkWholeRun(env())).toThrow(/after the last test/);
    expect(fs.readFileSync(summary, "utf8")).toContain("after the last test");
  });

  it("passes when every ERROR was allowed by the test it fell to", () => {
    const record = line("ERROR", "Agent streaming failed: llm=1 (x), thread_id=3");
    fs.writeFileSync(path.join(root, "logs", "backend.log"), record + "\nhttpx.ReadError\n");
    fs.writeFileSync(
      path.join(root, "e2e-allowed-backend-errors.ndjson"),
      JSON.stringify(record) + "\n"
    );
    expect(() => checkWholeRun(env())).not.toThrow();
    expect(fs.readFileSync(summary, "utf8")).toBe("");
  });

  it("fails the run on a request that went to the real Hugging Face Hub", () => {
    fs.writeFileSync(
      path.join(root, "logs", "backend.log"),
      [
        line("INFO", "HF search sizes: enriched=1/1"),
        line(
          "WARNING",
          "HTTP Error 429 thrown while requesting GET http://127.0.0.1:5123/x/resolve/main/a"
        ),
        line(
          "WARNING",
          "HTTP Error 503 thrown while requesting GET https://huggingface.co/api/models/a/b"
        ),
        line("INFO", "redirected to https://cas-bridge.xethub.hf.co/xet-bridge-us/abc"),
      ].join("\n") + "\n"
    );
    expect(() => checkWholeRun(env())).toThrow(/huggingface\.co\/api\/models\/a\/b/);
    const text = fs.readFileSync(summary, "utf8");
    expect(text).toContain("https://huggingface.co/api/models/a/b");
    expect(text).toContain("cas-bridge.xethub.hf.co");
    expect(text).not.toContain("127.0.0.1");
  });

  it("does nothing outside the launcher (a listing, a local dry run)", () => {
    expect(() => checkWholeRun({})).not.toThrow();
  });
});
