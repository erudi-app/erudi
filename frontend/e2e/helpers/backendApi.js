/**
 * A small client for the backend the app spawned, for the assertions a spec
 * makes on the API state beside what the window shows. Routes are relative to
 * `/erudi` (`api.get("/llms/local")`).
 *
 * The backend refuses every request without the launch's session token
 * (`X-Erudi-Session`, #89). The suite reads it from the app window over CDP
 * (`readSessionToken`), through the same preload bridge the window's own code
 * uses: the packaged app mints it and never takes one from outside.
 */

export const SESSION_HEADER = "X-Erudi-Session";

/**
 * The launch's session token, read in the app window.
 * @param {{evaluate: Function}} page - the app window (Playwright page).
 * @returns {Promise<string>}
 */
export async function readSessionToken(page) {
  const token = await page.evaluate(() => window.backendAPI?.getSessionToken?.() ?? null);
  if (typeof token !== "string" || !token) {
    throw new Error("the app window gave no session token (window.backendAPI.getSessionToken)");
  }
  return token;
}

export class BackendApiError extends Error {
  constructor(method, route, status, body) {
    super(`${method} ${route} answered HTTP ${status}: ${JSON.stringify(body)}`);
    this.name = "BackendApiError";
    this.status = status;
    this.body = body;
  }
}

/**
 * @param {string} backendUrl - `http://127.0.0.1:<port>`.
 * @param {{sessionToken: string, timeoutMs?: number}} options - the launch's
 *   session token (`readSessionToken`).
 */
export function createBackendApi(backendUrl, { sessionToken, timeoutMs = 30000 } = {}) {
  if (!sessionToken) throw new Error("createBackendApi needs the launch's session token");
  async function request(method, path, body) {
    const route = `/erudi${path}`;
    const headers = { [SESSION_HEADER]: sessionToken };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    const response = await fetch(`${backendUrl}${route}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: AbortSignal.timeout(timeoutMs),
    });
    const text = await response.text();
    let payload = text;
    if ((response.headers.get("content-type") || "").includes("application/json")) {
      payload = text ? JSON.parse(text) : null;
    }
    if (!response.ok) throw new BackendApiError(method, route, response.status, payload);
    return payload;
  }

  return {
    get: (path) => request("GET", path),
    post: (path, body) => request("POST", path, body ?? {}),
    put: (path, body) => request("PUT", path, body ?? {}),
    patch: (path, body) => request("PATCH", path, body ?? {}),
    delete: (path) => request("DELETE", path),
  };
}
