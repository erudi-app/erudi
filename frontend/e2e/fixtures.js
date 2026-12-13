/**
 * The fixtures every spec imports instead of `@playwright/test`'s own:
 *
 * - `e2e`: the app under test (helpers/environment.js), from the launcher.
 * - `appPage`: the app's window, over CDP. One connection per worker (one
 *   worker, one app); each test is traced, and a failing test keeps its trace
 *   and a screenshot under test-results/.
 * - `api`: the backend the app spawned (helpers/backendApi.js).
 * - `controlDir`: the inference mock's control directory (helpers/mockControl.js).
 * - `backendLog`, automatic: a test fails on an ERROR or CRITICAL record the
 *   backend wrote while it ran, unless it allowlists the record's message with
 *   `test.use({ allowedBackendErrors: [/^.../] })`.
 */
import { chromium, expect, test as base } from "@playwright/test";
import { createBackendApi } from "./helpers/backendApi";
import { BackendLog } from "./helpers/backendLog";
import { connectToApp } from "./helpers/cdp";
import { readE2eEnvironment } from "./helpers/environment";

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
      const connection = await connectToApp(chromium, e2e.cdpUrl, { timeoutMs: 60_000 });
      await use(connection);
      // Disconnects only: the launcher closes the app and checks its shutdown.
      await connection.browser.close();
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

  api: async ({ e2e }, use) => {
    await use(createBackendApi(e2e.backendUrl));
  },

  controlDir: async ({ e2e }, use) => {
    await use(e2e.controlDir);
  },

  backendLog: [
    async ({ e2e, allowedBackendErrors }, use, testInfo) => {
      const log = new BackendLog(e2e.backendLog);
      const mark = log.mark();
      await use(log);
      const unexpected = log.errorsSince(mark, allowedBackendErrors);
      if (unexpected.length) {
        await testInfo.attach("backend-errors", {
          body: unexpected.map((r) => r.text).join("\n\n"),
          contentType: "text/plain",
        });
      }
      expect(
        unexpected.map((r) => r.message),
        "ERROR records the backend wrote during the test"
      ).toEqual([]);
    },
    { auto: true },
  ],
});

export { expect };
