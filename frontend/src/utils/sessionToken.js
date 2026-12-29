// The local API's session token, main-process side (#89).
//
// The backend refuses every request that does not carry the token of the
// running launch in the X-Erudi-Session header (backend/src/core/session_token.py):
// CORS keeps a web page from reading the API's answers, the token keeps it from
// using the API at all, sandboxed `Origin: null` iframes included.
//
// Main mints the token once per launch and keeps it in memory. The backend it
// spawns gets it in its environment (utils/backendSpawn.js), never on its
// command line, which every user of the machine can list. The window asks for
// it over IPC (`backend:getSessionToken`, preload.js); only the app window's
// main frame, showing the app's own page, gets an answer. Main neither logs it
// nor writes it to disk. The tools that drive the app (the end-to-end suite,
// the packaged-app launcher, the eval harness) read it from the window over
// the DevTools protocol, as the window's own code does (Playwright's traces of
// the end-to-end suite record it, with the requests that carry it).
//
// One token for the whole launch, not one per backend: a backend restarted
// under the window (Retry, the engine switch) keeps the token the window
// already holds, and a request in flight across the restart never carries a
// stale one.
//
// A packaged app (a release or a smoke build) always mints its own and never
// takes one from its environment, so nothing outside the app can pin the
// token of a running release. `npm start` (not packaged) drives a backend the
// developer started by hand, so it takes ERUDI_SESSION_TOKEN from its
// environment: the same value the developer exported to that backend
// (scripts/dev/dev-start.sh exports one to both windows).

import { randomBytes } from "node:crypto";
import { pathToFileURL } from "node:url";

export const SESSION_TOKEN_ENV = "ERUDI_SESSION_TOKEN";

// What the backend accepts (src/core/session_token.py): 32 to 512 characters
// of base64url. A value outside it would only earn 401s.
const TOKEN_SHAPE = /^[A-Za-z0-9_-]{32,512}$/;

/** A fresh token: 32 random bytes, base64url (43 characters, no padding). */
export function mintSessionToken(random = randomBytes) {
  return random(32).toString("base64url");
}

/** Whether `value` has the shape the backend accepts. */
export function isSessionToken(value) {
  return typeof value === "string" && TOKEN_SHAPE.test(value);
}

/**
 * The launch's token, and a warning to log when a development run could not
 * take one from its environment.
 * @param {{isPackaged: boolean, env: object, mint?: () => string}} options
 * @returns {{token: string, source: "minted" | "environment", warning: string | null}}
 */
export function resolveSessionToken({ isPackaged, env, mint = mintSessionToken }) {
  if (isPackaged) return { token: mint(), source: "minted", warning: null };
  const value = env[SESSION_TOKEN_ENV];
  if (isSessionToken(value)) return { token: value, source: "environment", warning: null };
  const why = value ? "is malformed" : "is not set";
  return {
    token: mint(),
    source: "minted",
    warning:
      `Development run: ${SESSION_TOKEN_ENV} ${why}, so the backend started by hand will ` +
      "refuse this window's requests. Export the backend's value before `npm start` " +
      "(scripts/dev/dev-start.sh does it for both windows).",
  };
}

/** `url` parsed, or null when it is not a URL. */
function parseUrl(url) {
  try {
    return typeof url === "string" && url ? new URL(url) : null;
  } catch {
    // Not a URL: no page of the app's.
    return null;
  }
}

/**
 * Whether a frame's URL is the app's own page, on any of its hash routes: the
 * packaged renderer's index file, or the dev server's page in a development
 * run. The token is for that page only: whatever else the window might ever
 * show (a page a navigation guard let through, an error page) never gets it.
 * @param {{isPackaged: boolean, indexPath: string, devUrl: string, platform?: string,
 *   toFileUrl?: (path: string) => URL}} options - `platform` and `toFileUrl` (the
 *   index path as a file URL, on that platform) are for tests
 * @returns {(url: string | undefined) => boolean}
 */
export function appPageMatcher({
  isPackaged,
  indexPath,
  devUrl,
  platform = process.platform,
  toFileUrl = pathToFileURL,
}) {
  if (!isPackaged) {
    const dev = new URL(devUrl);
    return (url) => {
      const page = parseUrl(url);
      return !!page && page.origin === dev.origin && page.pathname === dev.pathname;
    };
  }
  // Compared decoded, and without the case of a Windows path (its drive
  // letter may come back lower-cased), never with the route (hash) or a query.
  const fold = (pathname) => {
    const decoded = decodeURIComponent(pathname);
    return platform === "win32" ? decoded.toLowerCase() : decoded;
  };
  const index = fold(toFileUrl(indexPath).pathname);
  return (url) => {
    const page = parseUrl(url);
    return !!page && page.protocol === "file:" && page.host === "" && fold(page.pathname) === index;
  };
}

/**
 * The `backend:getSessionToken` IPC handler: the token to the app window's
 * main frame while it shows the app's own page (`appPageMatcher`), null to
 * any other sender (a frame inside the page, another window, another page).
 * @param {{token: string, isTrustedSender: (event: object) => boolean,
 *   isAppPage: (url: string | undefined) => boolean}} deps
 * @returns {(event: object) => string | null}
 */
export function createSessionTokenHandler({ token, isTrustedSender, isAppPage }) {
  return (event) => (isTrustedSender(event) && isAppPage(event?.senderFrame?.url) ? token : null);
}
