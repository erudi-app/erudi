/**
 * Attach to the packaged app over the Chrome DevTools Protocol.
 *
 * The app is started by `scripts/ci/launch_packaged_app.py` with
 * `--remote-debugging-port=0`; the suite never starts it. Playwright's
 * `_electron.launch` is not an option: the packaged app's fuses turn
 * `--inspect` off (`enableNodeCliInspectArguments: false`).
 */
import { pollUntil } from "./poll";

/**
 * Wait until `GET /json/version` answers with an Electron user agent.
 * @param {string} cdpUrl - `http://127.0.0.1:<port>`.
 * @param {{timeoutMs?: number, intervalMs?: number}} [options]
 * @returns {Promise<object>} the version document.
 */
export function waitForDevTools(cdpUrl, { timeoutMs = 30000, intervalMs = 250 } = {}) {
  return pollUntil(
    async () => {
      const response = await fetch(`${cdpUrl}/json/version`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const version = await response.json();
      if (!String(version["User-Agent"] || "").includes("Electron/")) {
        throw new Error(`not an Electron browser: ${version["User-Agent"]}`);
      }
      return version;
    },
    { timeoutMs, intervalMs, what: `DevTools endpoint ${cdpUrl}/json/version` }
  );
}

/**
 * The app's renderer among the pages of the connected browser: never a
 * DevTools page or a blank one; a page already routed inside the app
 * (`#/erudi/...`) first.
 * @param {Array<{url: () => string}>} pages
 * @returns {object | null}
 */
export function pickAppPage(pages) {
  const candidates = pages.filter((p) => {
    const url = p.url();
    return url && !url.startsWith("devtools://") && url !== "about:blank";
  });
  return candidates.find((p) => p.url().includes("#/erudi")) || candidates[0] || null;
}

/**
 * Connect to the app and find its window, all within `timeoutMs`: the
 * DevTools endpoint, the CDP connection and the window share one budget, so a
 * caller's own timeout set above it always sees this function's error (with
 * the pages it saw) rather than its own.
 * @param {{connectOverCDP: Function}} chromium - Playwright's `chromium`.
 * @param {string} cdpUrl
 * @param {{timeoutMs?: number, intervalMs?: number}} [options]
 * @returns {Promise<{browser: object, page: object}>}
 */
export async function connectToApp(chromium, cdpUrl, { timeoutMs = 30000, intervalMs = 250 } = {}) {
  const deadline = Date.now() + timeoutMs;
  const left = () => Math.max(1, deadline - Date.now());
  await waitForDevTools(cdpUrl, { timeoutMs: left(), intervalMs });
  // `isLocal`: the app runs on this machine (the launcher started it), so
  // Playwright hands the window file paths (`setInputFiles`), which Electron
  // resolves to real files, instead of uploading path-less copies.
  const browser = await chromium.connectOverCDP(cdpUrl, { timeout: left(), isLocal: true });
  let seen = [];
  try {
    const page = await pollUntil(
      () => {
        const pages = browser.contexts().flatMap((context) => context.pages());
        seen = pages.map((p) => p.url());
        return pickAppPage(pages);
      },
      { timeoutMs: left(), intervalMs, what: "the app window" }
    );
    return { browser, page };
  } catch (error) {
    await browser.close();
    throw new Error(`${error.message}; pages seen: ${JSON.stringify(seen)}`);
  }
}
