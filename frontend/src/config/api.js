// API Configuration
// Centralized API base URL for all frontend requests.
//
// The backend picks a free port at startup (it prefers Erudi's canonical 27182
// but scans 27182–27199 if it's taken) and announces the resolved port via its
// lifecycle events, which main.js forwards to the renderer. App.jsx calls
// setBackendPort() with that port before rendering the app, so every request
// targets the right port instead of the hardcoded default. `API_BASE_URL` is an
// ESM live binding — call sites that interpolate it at request time see the update.
//
// Why 27182: it's the leading digits of Euler's number e (2.7182…), a wink for an
// app for erudites — and a practically safe default (IANA-unassigned, below every
// OS's ephemeral range, clear of common dev/LLM ports). See backend/run.py.

const DEFAULT_PORT = 27182;
let currentPort = DEFAULT_PORT;

export let API_BASE_URL = `http://127.0.0.1:${currentPort}/erudi`;

/** Point the renderer at the backend's actually-resolved port. */
export function setBackendPort(port) {
  const p = Number(port);
  if (!p || p === currentPort) return;
  currentPort = p;
  API_BASE_URL = `http://127.0.0.1:${currentPort}/erudi`;
}

/** Current API base URL (use this in long-lived objects, never cache the value). */
export function getApiBaseUrl() {
  return API_BASE_URL;
}

// ── Session token (#89) ──────────────────────────────────────────────────────
// The backend refuses every request without the launch's session token in this
// header (backend/src/core/session_token.py). The token lives in the main
// process (utils/sessionToken.js); the window reads it once through the preload
// bridge (`window.backendAPI.getSessionToken`) and keeps it in memory only:
// never in the URL, never in localStorage. Every request the window makes to
// the backend goes through services/api/client.js, which adds the header; the
// one raw fetch (components/ConnectionStatus.jsx) adds it too.

export const SESSION_HEADER = "X-Erudi-Session";

let sessionToken = null;
let pendingRead = null;

function bridgeReader() {
  const read = typeof window === "undefined" ? undefined : window.backendAPI?.getSessionToken;
  return typeof read === "function" ? read : null;
}

/**
 * The session header, without waiting, when no read is needed: the header once
 * the token is known, `{}` where there is no bridge to ask (unit tests, a plain
 * browser, which the backend then refuses). Null when the bridge has not been
 * asked yet: await `sessionHeaders()` then.
 * @returns {Object|null}
 */
export function cachedSessionHeaders() {
  if (sessionToken) return { [SESSION_HEADER]: sessionToken };
  return bridgeReader() ? null : {};
}

/**
 * The session header for a request: `{"X-Erudi-Session": token}`, or `{}` when
 * the token cannot be read (the request then gets the backend's 401). One read
 * of the bridge serves every request after it; a failed or empty read is not
 * kept, so the next request asks again.
 * @returns {Promise<Object>}
 */
export async function sessionHeaders() {
  const cached = cachedSessionHeaders();
  if (cached) return cached;
  if (!pendingRead) {
    const read = bridgeReader();
    pendingRead = Promise.resolve()
      .then(() => read())
      .then(
        (token) => {
          if (typeof token === "string" && token) sessionToken = token;
        },
        // No header: the request carries on and the backend's 401 says why,
        // in the API client's own log entry.
        () => {}
      )
      .finally(() => {
        pendingRead = null;
      });
  }
  await pendingRead;
  return sessionToken ? { [SESSION_HEADER]: sessionToken } : {};
}

/** Test helper: forget the token read so far. */
export function resetSessionTokenForTests() {
  sessionToken = null;
  pendingRead = null;
}
