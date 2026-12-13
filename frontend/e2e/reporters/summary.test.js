import { afterEach, beforeEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import SummaryReporter, { renderRow } from "./summary";

const fakeTest = (title, file = "boot.spec.js") => ({
  title,
  titlePath: () => ["", file, title],
  location: { file: path.join("/repo/frontend/e2e", file), line: 1 },
});

const passed = { status: "passed", duration: 1234, errors: [] };
const failed = {
  status: "failed",
  duration: 15000,
  errors: [
    { message: "\u001b[31mError: expect(locator).toBeVisible() failed\u001b[39m\n\nLocator: x" },
  ],
};

let dir;
let file;
beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), "erudi-summary-"));
  file = path.join(dir, "summary.md");
  fs.writeFileSync(file, "### End-to-end: fresh-install (Linux, advisory)\n\n- Launched: yes\n");
});
afterEach(() => {
  fs.rmSync(dir, { recursive: true, force: true });
});

const read = () => fs.readFileSync(file, "utf8");

describe("SummaryReporter", () => {
  it("writes each test as it ends, then the outcome and the failures", () => {
    const reporter = new SummaryReporter({ file, os: "Linux", group: "fresh-install" });
    reporter.onTestEnd(fakeTest("the backend is ready"), passed);
    // On disk already: a run cut by the step's timeout still shows its tests.
    expect(read()).toContain("| boot.spec.js › the backend is ready | passed | 1.2 s |");
    expect(read()).toContain("#### End-to-end tests (Linux, group fresh-install)");
    reporter.onTestEnd(fakeTest("the Models page renders offline"), failed);
    reporter.onEnd({ status: "failed", duration: 20000 });
    const text = read();
    expect(text.startsWith("### End-to-end: fresh-install")).toBe(true);
    expect(text.match(/\| Test \| Status \| Duration \|/g)).toHaveLength(1);
    expect(text).toContain("| boot.spec.js › the Models page renders offline | failed | 15.0 s |");
    expect(text).toContain("Result: failed, 1 passed, 1 failed, 20.0 s");
    expect(text).toContain("Error: expect(locator).toBeVisible() failed");
    expect(text).not.toContain("\u001b[");
    expect(text).not.toContain("Locator: x");
  });

  it("says so cleanly when no test ran", () => {
    const reporter = new SummaryReporter({ file, os: "Windows", group: "fresh-install" });
    reporter.onEnd({ status: "failed", duration: 2000 });
    const text = read();
    expect(text).toContain("#### End-to-end tests (Windows, group fresh-install)");
    expect(text).toContain("No test ran (failed, 2.0 s).");
    expect(text).not.toContain("| Test |");
    expect(text).not.toMatch(/, ,|undefined/);
  });

  it("writes nothing without a summary file", () => {
    const reporter = new SummaryReporter({ file: "" });
    reporter.onTestEnd(fakeTest("t"), passed);
    expect(() => reporter.onEnd({ status: "passed", duration: 1 })).not.toThrow();
    expect(reporter.printsToStdio()).toBe(false);
  });
});

describe("renderRow", () => {
  it("keeps a pipe in a title from breaking the table", () => {
    expect(renderRow({ title: "a | b", status: "passed", duration: 10 })).toBe(
      "| a \\| b | passed | 0.0 s |\n"
    );
  });
});
