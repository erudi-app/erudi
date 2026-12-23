// The window's console errors, recorded in the app log.
//
// A window that stays empty usually says why only in its own console: a
// bundle that fails to parse, a module that throws while it is evaluated
// (before `installGlobalErrorCapture` runs), a script the Content Security
// Policy refuses. None of these reach the renderer's logger, so
// main.js hands every `console-message` of the window to the forwarder below,
// which writes the errors as `[renderer:console] ERROR <message> (<file>:<line>)`,
// the shape appLogTail and the Diagnostics page read.
//
// One record per failure: a console error another writer already records is
// left to it, and so is what the app blocks by design.
//   - The renderer logger's own lines (`[<namespace>] ...`, utils/logger.js)
//     reach the log through the `renderer-log` bridge.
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

const IMAGE_CSP_REFUSAL_RE = /^Loading the image '[^']*' violates /;

/**
 * The file a console message came from, without its folders: a packaged
 * app's path names the user's home on Windows and Linux, and this text is
 * meant to be pasted into a public issue.
 * @param {*} sourceId - The URL of the message's source.
 * @returns {string} "" when there is none.
 */
function sourceFile(sourceId) {
  if (typeof sourceId !== "string" || !sourceId) return "";
  const withoutQuery = sourceId.split(/[?#]/, 1)[0];
  const parts = withoutQuery.split(/[\\/]/);
  return parts[parts.length - 1] || "";
}

/**
 * Whether this console error is left out: another writer records it, or the
 * app blocks it by design.
 * @param {string} message - The console text.
 * @returns {boolean}
 */
function leftOut(message) {
  return LOGGER_LINE_RE.test(message) || IMAGE_CSP_REFUSAL_RE.test(message);
}

/**
 * The app-log record of one console message, or null when it is not an
 * error or another writer records it.
 * @param {{level?: string, message?: string, sourceId?: string, lineNumber?: number}} details -
 *   Electron's `console-message` event (its level is "info", "warning",
 *   "error" or "debug").
 * @returns {string|null} The text to hand to main's `log()`.
 */
export function rendererConsoleRecord(details) {
  if (!details || details.level !== "error") return null;
  const raw = typeof details.message === "string" ? details.message : "";
  const sourceId = typeof details.sourceId === "string" ? details.sourceId : "";
  if (!raw || leftOut(raw)) return null;
  const message =
    raw.length > MAX_CONSOLE_CHARS
      ? `${raw.slice(0, MAX_CONSOLE_CHARS)}... [+${raw.length - MAX_CONSOLE_CHARS}]`
      : raw;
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
 * nothing more.
 * @param {(text: string) => void} write - main's `log()`.
 * @param {{maxDistinct?: number}} [options]
 * @returns {(details: object) => void} Never throws.
 */
export function createRendererConsoleForwarder(
  write,
  { maxDistinct = MAX_DISTINCT_CONSOLE_ERRORS } = {}
) {
  const seen = new Set();
  let stopped = false;
  return (details) => {
    try {
      if (stopped) return;
      const record = rendererConsoleRecord(details);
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
}
