/**
 * A Playwright reporter that writes the run as Markdown: the outcome, one row
 * per test with its duration, then the first line of each failure. It writes
 * to `ERUDI_E2E_SUMMARY_FILE`, which scripts/ci/launch_packaged_app.py sets and
 * adds to the GitHub job summary after its own lines (launch, suite outcome,
 * close). The console output stays the `list` reporter's; the logs, the mock
 * journal and the traces of a failure go up as an artifact
 * (app-build-smoke.yml).
 */
import fs from "node:fs";

const OS_NAMES = { linux: "Linux", darwin: "macOS", win32: "Windows" };

// eslint-disable-next-line no-control-regex -- the colour codes Playwright writes
const ANSI = /\u001b\[[0-9;]*m/g;

const seconds = (ms) => `${(ms / 1000).toFixed(1)} s`;
const cell = (text) => String(text).replace(/\|/g, "\\|");

/**
 * @param {{os: string, status: string, duration: number,
 *   rows: Array<{title: string, status: string, duration: number, error: string | null}>}} run
 * @returns {string}
 */
export function renderSummary({ os, status, duration, rows }) {
  const count = (s) => rows.filter((r) => r.status === s).length;
  const counts = ["passed", "failed", "timedOut", "skipped", "interrupted"]
    .filter((s) => count(s))
    .map((s) => `${count(s)} ${s}`);
  const lines = [
    "",
    `#### End-to-end tests (${os}): ${status}, ${counts.join(", ")}, ${seconds(duration)}`,
    "",
    "| Test | Status | Duration |",
    "|---|---|---|",
    ...rows.map((r) => `| ${cell(r.title)} | ${r.status} | ${seconds(r.duration)} |`),
  ];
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
  /** @param {{file?: string, os?: string}} [options] */
  constructor({ file = process.env.ERUDI_E2E_SUMMARY_FILE, os } = {}) {
    this.file = file;
    this.os = os || OS_NAMES[process.platform] || process.platform;
    this.rows = [];
  }

  printsToStdio() {
    return false;
  }

  onTestEnd(test, result) {
    this.rows.push({
      title: test.titlePath().filter(Boolean).join(" › "),
      status: result.status,
      duration: result.duration,
      error: result.errors?.length ? firstLine(result.errors[0]) : null,
    });
  }

  onEnd(result) {
    if (!this.file) return;
    const text = renderSummary({
      os: this.os,
      status: result.status,
      duration: result.duration,
      rows: this.rows,
    });
    fs.appendFileSync(this.file, text, "utf8");
  }
}
