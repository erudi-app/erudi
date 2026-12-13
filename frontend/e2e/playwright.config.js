// The end-to-end suite drives the PACKAGED app over CDP; it never starts it.
// scripts/ci/launch_packaged_app.py launches the app, runs this suite while
// the app is up, then closes the app (frontend/e2e/README.md).
import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: ".",
  // The specs only: the *.test.js files beside them are the helpers' unit
  // tests, which Vitest runs.
  testMatch: "**/*.spec.js",
  outputDir: "test-results",
  // One app instance per run: the specs share it, one at a time.
  workers: 1,
  fullyParallel: false,
  retries: 0,
  forbidOnly: !!process.env.CI,
  timeout: 60_000,
  expect: { timeout: 15_000 },
  // Under the launcher's own bound for the command (--command-timeout, 600 s),
  // so a stuck run ends with Playwright's report.
  globalTimeout: 540_000,
  reporter: [["list"], ["./reporters/summary.js"]],
});
