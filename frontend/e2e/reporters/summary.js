/**
 * A Playwright reporter that writes the run as Markdown, as it goes: a row per
 * test as soon as it ends, then the outcome and the first line of each
 * failure. It appends to `ERUDI_E2E_SUMMARY_FILE`, the GitHub job summary the
 * launcher (scripts/ci/launch_packaged_app.py) writes its own launch facts to
 * before the suite starts and its close facts to after: a step cut by its
 * timeout still shows the tests that ran. The console output stays the `list`
 * reporter's; the logs, the mock journal and the traces of a failure go up as
 * an artifact (app-build-smoke.yml).
 */
import fs from "node:fs";

const OS_NAMES = { linux: "Linux", darwin: "macOS", win32: "Windows" };

// eslint-disable-next-line no-control-regex -- the colour codes Playwright writes
const ANSI = /\u001b\[[0-9;]*m/g;

const seconds = (ms) => `${(ms / 1000).toFixed(1)} s`;
const cell = (text) => String(text).replace(/\|/g, "\\|");

const heading = (os, group) =>
  `\n#### End-to-end tests (${os}${group ? `, group ${group}` : ""})\n\n`;

/** @param {{title: string, status: string, duration: number}} row */
export function renderRow({ title, status, duration }) {
  return `| ${cell(title)} | ${status} | ${seconds(duration)} |\n`;
}

function renderEnd({ status, duration, rows }) {
  const count = (s) => rows.filter((r) => r.status === s).length;
  const counts = ["passed", "failed", "timedOut", "skipped", "interrupted"]
    .filter((s) => count(s))
    .map((s) => `${count(s)} ${s}`);
  const lines = ["", `Result: ${[status, ...counts, seconds(duration)].join(", ")}`];
  const failures = rows.filter((r) => r.error);
  if (failures.length) {
    lines.push("", "Failures:", "");
    for (const r of failures) lines.push(`- ${cell(r.title)}: \`${r.error}\``);
  }
  return lines.join("\n") + "\n";
}

function firstLine(error) {
  const text = String(error?.message ?? error?.value ?? "").replace(ANSI, "");
  return text.split("\n").find((l) => l.trim()) || "unknown error";
}

export default class SummaryReporter {
  /** @param {{file?: string, os?: string, group?: string}} [options] */
  constructor({
    file = process.env.ERUDI_E2E_SUMMARY_FILE,
    os,
    group = process.env.ERUDI_E2E_GROUP,
  } = {}) {
    this.file = file;
    this.os = os || OS_NAMES[process.platform] || process.platform;
    this.group = group;
    this.rows = [];
  }

  printsToStdio() {
    return false;
  }

  write(text) {
    if (this.file) fs.appendFileSync(this.file, text, "utf8");
  }

  onTestEnd(test, result) {
    const row = {
      title: test.titlePath().filter(Boolean).join(" › "),
      status: result.status,
      duration: result.duration,
      error: result.errors?.length ? firstLine(result.errors[0]) : null,
    };
    if (!this.rows.length) {
      this.write(heading(this.os, this.group) + "| Test | Status | Duration |\n|---|---|---|\n");
    }
    this.rows.push(row);
    this.write(renderRow(row));
  }

  onEnd(result) {
    if (!this.rows.length) {
      this.write(
        heading(this.os, this.group) +
          `No test ran (${result.status}, ${seconds(result.duration)}).\n`
      );
      return;
    }
    this.write(renderEnd({ status: result.status, duration: result.duration, rows: this.rows }));
  }
}
