import { afterEach, beforeEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import SummaryReporter, { renderSummary } from "./summary";

const fakeTest = (title, file = "boot.spec.js") => ({
  title,
  titlePath: () => ["", file, title],
  location: { file: path.join("/repo/frontend/e2e", file), line: 1 },
});

let dir;
beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), "erudi-summary-"));
});
afterEach(() => {
  fs.rmSync(dir, { recursive: true, force: true });
});

describe("SummaryReporter", () => {
  it("appends one row per test and the first line of each failure", () => {
    const file = path.join(dir, "summary.md");
    fs.writeFileSync(file, "### Packaged app launch\n");
    const reporter = new SummaryReporter({ file, os: "Linux" });
    reporter.onTestEnd(fakeTest("the backend is ready"), {
      status: "passed",
      duration: 1234,
      errors: [],
    });
    reporter.onTestEnd(fakeTest("the Models page renders offline"), {
      status: "failed",
      duration: 15000,
      errors: [
        {
          message: "\u001b[31mError: expect(locator).toBeVisible() failed\u001b[39m\n\nLocator: x",
        },
      ],
    });
    reporter.onEnd({ status: "failed", duration: 20000 });
    const text = fs.readFileSync(file, "utf8");
    expect(text.startsWith("### Packaged app launch\n")).toBe(true);
    expect(text).toContain("End-to-end tests (Linux): failed, 1 passed, 1 failed, 20.0 s");
    expect(text).toContain("| boot.spec.js › the backend is ready | passed | 1.2 s |");
    expect(text).toContain("| boot.spec.js › the Models page renders offline | failed | 15.0 s |");
    expect(text).toContain("Error: expect(locator).toBeVisible() failed");
    expect(text).not.toContain("\u001b[");
    expect(text).not.toContain("Locator: x");
  });

  it("writes nothing without a summary file", () => {
    const reporter = new SummaryReporter({ file: "" });
    reporter.onTestEnd(fakeTest("t"), { status: "passed", duration: 1, errors: [] });
    expect(() => reporter.onEnd({ status: "passed", duration: 1 })).not.toThrow();
    expect(reporter.printsToStdio()).toBe(false);
  });
});

describe("renderSummary", () => {
  it("keeps a pipe in a title from breaking the table", () => {
    const text = renderSummary({
      os: "Windows",
      status: "passed",
      duration: 1000,
      rows: [{ title: "a | b", status: "passed", duration: 10, error: null }],
    });
    expect(text).toContain("| a \\| b | passed | 0.0 s |");
  });
});
