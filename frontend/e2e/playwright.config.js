// The end-to-end suite drives the PACKAGED app over CDP; it never starts it.
// scripts/ci/run_e2e_suite.py starts one app per group of groups.json, each on
// a fresh data root, and runs this config with the group in ERUDI_E2E_GROUP
// (frontend/e2e/README.md).
import fs from "node:fs";
import path from "node:path";
import { defineConfig } from "@playwright/test";
import { globalTimeoutFor, testMatchFor } from "./helpers/groups";

const group = process.env.ERUDI_E2E_GROUP;
const manifest = JSON.parse(fs.readFileSync(path.join(__dirname, "groups.json"), "utf8"));

export default defineConfig({
  testDir: ".",
  // The group's specs (all of them on a local run without a group); the
  // *.test.js files beside them are the helpers' unit tests, which Vitest runs.
  testMatch: testMatchFor(manifest, group, __dirname),
  // One folder per group: Playwright empties its output folder when it starts,
  // and the next group must not wipe the traces of the previous one.
  outputDir: path.join("test-results", group || "all"),
  // One app per group: its specs share it, one at a time.
  workers: 1,
  fullyParallel: false,
  retries: 0,
  forbidOnly: !!process.env.CI,
  timeout: 60_000,
  expect: { timeout: 15_000 },
  // Under the group's budget, which the launcher stops the run at
  // (run_e2e_suite.py, ERUDI_E2E_GLOBAL_TIMEOUT_MS), so a stuck run ends with
  // Playwright's report.
  globalTimeout: globalTimeoutFor(process.env),
  globalTeardown: "./globalTeardown.js",
  reporter: [["list"], ["./reporters/summary.js"]],
});
