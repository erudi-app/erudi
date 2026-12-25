/**
 * Whether main is stopping the backend for good: a quit or Clear All Data.
 *
 * Main announces it (`backend_stopping`, App.jsx records it here) before it
 * stops the backend. From then on a request that gets no answer failed because
 * of that stop, which the user asked for: it is no error (docs/logging.md). The
 * API client marks the failure's error object, and the logger writes a record
 * that carries the mark at `info`, so every page that logs the error it caught
 * follows without knowing about quitting.
 *
 * The announcement is made by paths that end in a quit, and a backend restart
 * is not announced. A ready backend clears it (App.jsx), so a stop that did not
 * end in a quit could not hide later failures.
 */
const MARK = "duringBackendStop";

let stopping = false;

export function markBackendStopping() {
  stopping = true;
}

export function isBackendStopping() {
  return stopping;
}

export function resetBackendStopping() {
  stopping = false;
}

/**
 * Mark a request's failure as caused by the stop, when one is under way. Call
 * it only for a request that got no answer: a status that came back is the
 * backend's own word and keeps its level.
 * @param {Error} error - The failure that is about to be thrown.
 * @returns {boolean} Whether the stop explains it.
 */
export function markIfBackendStopping(error) {
  // A rejection that is no object cannot carry the mark: it goes on as it is.
  if (!stopping || !error || typeof error !== "object") return false;
  error[MARK] = true;
  return true;
}

/**
 * Whether what a logger call attached is a failure the stop explains.
 * @param {*} data - An error, or a record built from one.
 */
export function isFromBackendStop(data) {
  return data?.[MARK] === true;
}

/** The mark of `error`, to spread into a log record built from it. */
export function backendStopMark(error) {
  return isFromBackendStop(error) ? { [MARK]: true } : {};
}
