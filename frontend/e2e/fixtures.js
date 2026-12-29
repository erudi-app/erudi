/**
 * The fixtures every spec imports instead of `@playwright/test`'s own:
 *
 * - `e2e`: the app under test (helpers/environment.js), from the launcher.
 * - `appPage`: the app's window, over CDP. One connection per worker (one
 *   worker, one app); each test is traced, and a failing test keeps its trace
 *   and a screenshot under test-results/.
 * - `api`: the backend the app runs (helpers/backendApi.js), the one the app
 *   log named last, with the launch's session token read from the window.
 * - `sessionToken`: that token (#89), for a spec that builds its own client.
 * - `controlDir`: the inference mock's control directory (helpers/mockControl.js).
 * - `backendLog`, automatic: a test fails on an ERROR or CRITICAL record the
 *   backend wrote since the previous test settled (the first test: since the
 *   run started), unless one of its `allowedBackendErrors` matches it: a
 *   RegExp over the record's message, or a function of the record such as
 *   `holdTimeoutError({ threadId })`. What a test allowed is recorded for the
 *   scan of the whole log at the end of the run (globalTeardown.js), which
 *   fails on anything no test allowed.
 */
import { chromium, expect, test as base } from "@playwright/test";
import { createBackendApi, readSessionToken } from "./helpers/backendApi";
import { BackendLog, LogCursor, recordAllowedErrors } from "./helpers/backendLog";
import { connectToApp } from "./helpers/cdp";
import { currentBackendUrl, readE2eEnvironment } from "./helpers/environment";

export const test = base.extend({
  allowedBackendErrors: [[], { option: true }],

  e2e: [
    // eslint-disable-next-line no-empty-pattern -- Playwright's fixture signature
    async ({}, use) => {
      await use(readE2eEnvironment(process.env));
    },
    { scope: "worker" },
  ],

  appConnection: [
    async ({ e2e }, use) => {
      // Within the fixture's own timeout, so a failure reports the pages seen.
      const connection = await connectToApp(chromium, e2e.cdpUrl, { timeoutMs: 60_000 });
      await use(connection);
      // Disconnects only: the launcher closes the app and checks its shutdown.
      await connection.browser.close();
    },
    { scope: "worker", timeout: 90_000 },
  ],

  // One cursor per run: each test's window starts where the previous one's
  // ended, so a record written between two tests falls to the next one.
  logCursor: [
    async ({ e2e }, use) => {
      await use(new LogCursor(new BackendLog(e2e.backendLog)));
    },
    { scope: "worker" },
  ],

  appPage: async ({ appConnection }, use, testInfo) => {
    const { page } = appConnection;
    const context = page.context();
    await context.tracing.start({ screenshots: true, snapshots: true, title: testInfo.title });
    await use(page);
    const failed = testInfo.status !== testInfo.expectedStatus;
    try {
      if (failed) {
        const trace = testInfo.outputPath("trace.zip");
        await context.tracing.stop({ path: trace });
        testInfo.attachments.push({ name: "trace", path: trace, contentType: "application/zip" });
        const screenshot = testInfo.outputPath("failure.png");
        await page.screenshot({ path: screenshot });
        testInfo.attachments.push({
          name: "screenshot",
          path: screenshot,
          contentType: "image/png",
        });
      } else {
        await context.tracing.stop();
      }
    } catch (error) {
      // The window may be gone with the failure: its error stays the test's.
      testInfo.annotations.push({ type: "warning", description: `no trace: ${error.message}` });
    }
  },

  // The launch's session token (#89): one per app launch, kept across a
  // backend restart, so read once per worker from the window.
  sessionToken: [
    async ({ appConnection }, use) => {
      await use(await readSessionToken(appConnection.page));
    },
    { scope: "worker" },
  ],

  // The backend the app runs now: a backend restarted by an earlier test
  // (the inference engine switch) may answer on another port.
  api: async ({ e2e, sessionToken }, use) => {
    await use(createBackendApi(currentBackendUrl(e2e), { sessionToken }));
  },

  controlDir: async ({ e2e }, use) => {
    await use(e2e.controlDir);
  },

  backendLog: [
    async ({ e2e, logCursor, allowedBackendErrors }, use, testInfo) => {
      await use(logCursor.log);
      const { unexpected, allowed } = logCursor.settle(allowedBackendErrors);
      recordAllowedErrors(e2e.allowedErrorsFile, allowed);
      if (unexpected.length) {
        await testInfo.attach("backend-errors", {
          body: unexpected.map((r) => r.text).join("\n\n"),
          contentType: "text/plain",
        });
      }
      expect(
        unexpected.map((r) => r.message),
        "ERROR records the backend wrote since the previous test"
      ).toEqual([]);
    },
    { auto: true },
  ],
});

export { expect };
