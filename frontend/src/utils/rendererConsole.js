// The window's console errors, recorded in the app log.
//
// A window that stays empty usually says why only in its own console: a
// bundle that fails to parse, a module that throws while it is evaluated
// (before `installGlobalErrorCapture` runs), a script the Content Security
// Policy refuses. None of these reach the renderer's logger, so
// main.js hands every `console-message` of the window to the forwarder below,
// which writes the errors as `[renderer:console] ERROR <message> (<file>:<line>)`,
// the shape appLogTail and the Diagnostics page read. A file URL or an
// absolute path, in the source or in the message, is reduced to its file
// name: a packaged app's paths name the user's home on Windows and Linux,
// and this text is meant to be pasted into a public issue.
//
// One record per failure: a console error another writer already records is
// left to it, and so is what the app blocks by design.
//   - The renderer logger's own lines (`[<namespace>] ...`, utils/logger.js)
//     reach the log through the `renderer-log` bridge. Not when the preload
//     failed: the bridge is then missing (main.js calls `preloadFailed`), and
//     the line is the only trace of what the logger recorded, an uncaught
//     error included; until a `renderer-log` message comes from the window
//     after all (`bridgeReached`: a preload that failed after it exposed the
//     bridge).
//   - Electron's own messages (a source under `node:electron/` or
//     `electron/js2c/`): the one an app hits is "Unable to load preload
//     script" followed by the error, which main.js records from the
//     `preload-error` event.
//   - A Content Security Policy refusal of an image ("Loading the image
//     '...' violates ..."): the policy keeps remote images out on purpose
//     (webpack.config.js, main.js), so a model's markdown image link is
//     blocked by design.
//   - An uncaught error or rejection once the global capture is installed:
//     the capture records it and marks it handled (utils/errorCapture.js),
//     and Chromium prints nothing for a handled one.
//   - An error a React error boundary caught: the boundary records it, and
//     the root is created without React's console report of it (index.jsx).
// A failed request (a 4xx answer, a refused connection) prints nothing the
// main process receives, so the API client's own records stand alone.
//
// Pure: main.js cannot be imported by the test runner, so what can be tested
// lives here and main.js only wires it to its `log()`.

/** Characters kept of one console message. */
export const MAX_CONSOLE_CHARS = 4000;

/** Distinct console errors recorded per window before the forwarder stops. */
export const MAX_DISTINCT_CONSOLE_ERRORS = 100;

/** The renderer logger's console prefix: `[<namespace>] ` (utils/logger.js). */
const LOGGER_LINE_RE = /^\[[^\]\r\n]+\] /;

/** Only the prefix: the URL that follows is a model's and may hold a quote. */
const IMAGE_CSP_REFUSAL_RE = /^Loading the image '/;

/** The source of a message Electron itself prints. */
const ELECTRON_SOURCE_RE = /^(?:node:electron\/|electron\/js2c\/)/;

// What a path ends at: whitespace, a quote, a bracket.
const PATH_CHARS = "[^\\s'\"()<>\\[\\]]*";
// A file URL, a Windows drive path, and an absolute POSIX path under a root
// that holds users' files or the app (never `/erudi/...`, the backend's
// routes, nor a web URL's path).
const PATH_RE = new RegExp(
  [
    `file:\\/\\/${PATH_CHARS}`,
    `\\b[A-Za-z]:[\\\\/]${PATH_CHARS}`,
    `(?<![\\w.:/])\\/(?:Users|home|root|tmp|private|var|Volumes|Applications|opt|mnt|media|snap|usr)\\/${PATH_CHARS}`,
  ].join("|"),
  "g"
);

/** The last non-empty segment of a path or a file URL. */
function lastSegment(path) {
  const parts = path.split(/[\\/]/).filter(Boolean);
  return parts[parts.length - 1] || path;
}

/**
 * The text with every file URL and absolute path reduced to its file name
 * (`index.js:2:10` keeps its position).
 * @param {string} text
 * @returns {string}
 */
export function withoutFolders(text) {
  return String(text).replace(PATH_RE, lastSegment);
}

/**
 * The file a console message came from, without its folders.
 * @param {*} sourceId - The URL of the message's source.
 * @returns {string} "" when there is none.
 */
function sourceFile(sourceId) {
  if (typeof sourceId !== "string" || !sourceId) return "";
  return lastSegment(sourceId.split(/[?#]/, 1)[0]);
}

/**
 * Whether this console error is left out: another writer records it, or the
 * app blocks it by design.
 * @param {string} message - The console text.
 * @param {string} sourceId - Where it came from.
 * @param {boolean} keepLoggerLines - The bridge is missing (the preload failed).
 * @returns {boolean}
 */
function leftOut(message, sourceId, keepLoggerLines) {
  return (
    (!keepLoggerLines && LOGGER_LINE_RE.test(message)) ||
    IMAGE_CSP_REFUSAL_RE.test(message) ||
    ELECTRON_SOURCE_RE.test(sourceId)
  );
}

/**
 * The app-log record of one console message, or null when it is not an
 * error or another writer records it.
 * @param {{level?: string, message?: string, sourceId?: string, lineNumber?: number}} details -
 *   Electron's `console-message` event (its level is "info", "warning",
 *   "error" or "debug").
 * @param {{keepLoggerLines?: boolean}} [options] - `keepLoggerLines`: the
 *   bridge is missing, so the logger's lines are written here.
 * @returns {string|null} The text to hand to main's `log()`.
 */
export function rendererConsoleRecord(details, { keepLoggerLines = false } = {}) {
  if (!details || details.level !== "error") return null;
  const raw = typeof details.message === "string" ? details.message : "";
  const sourceId = typeof details.sourceId === "string" ? details.sourceId : "";
  if (!raw || leftOut(raw, sourceId, keepLoggerLines)) return null;
  const text = withoutFolders(raw);
  const message =
    text.length > MAX_CONSOLE_CHARS
      ? `${text.slice(0, MAX_CONSOLE_CHARS)}... [+${text.length - MAX_CONSOLE_CHARS}]`
      : text;
  const file = sourceFile(sourceId);
  const where = file
    ? ` (${file}${Number.isInteger(details.lineNumber) ? `:${details.lineNumber}` : ""})`
    : "";
  return `[renderer:console] ERROR ${message}${where}`;
}

/**
 * A `console-message` listener for one window: each distinct error is
 * written once, so a loop that prints the same error costs one line; past
 * `maxDistinct` distinct errors it writes one line saying it stops, then
 * nothing more. `preloadFailed()` (the window's `preload-error`) makes it
 * keep the logger's lines, and `bridgeReached()` (a `renderer-log` message
 * from the window) leave them to the bridge again.
 * @param {(text: string) => void} write - main's `log()`.
 * @param {{maxDistinct?: number}} [options]
 * @returns {((details: object) => void) & {preloadFailed: () => void, bridgeReached: () => void}}
 *   Never throws.
 */
export function createRendererConsoleForwarder(
  write,
  { maxDistinct = MAX_DISTINCT_CONSOLE_ERRORS } = {}
) {
  const seen = new Set();
  let stopped = false;
  let keepLoggerLines = false;
  const forward = (details) => {
    try {
      if (stopped) return;
      const record = rendererConsoleRecord(details, { keepLoggerLines });
      if (record === null || seen.has(record)) return;
      if (seen.size >= maxDistinct) {
        stopped = true;
        write(
          `[renderer:console] WARN ${maxDistinct} distinct console errors recorded; ` +
            "the window's further console errors are not"
        );
        return;
      }
      seen.add(record);
      write(record);
    } catch {
      // Logging must never crash the main process.
    }
  };
  forward.preloadFailed = () => {
    keepLoggerLines = true;
  };
  forward.bridgeReached = () => {
    keepLoggerLines = false;
  };
  return forward;
}
