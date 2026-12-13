/**
 * A small client for the backend the app spawned, for the assertions a spec
 * makes on the API state beside what the window shows. Routes are relative to
 * `/erudi` (`api.get("/llms/local")`).
 */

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
 * @param {{timeoutMs?: number}} [options]
 */
export function createBackendApi(backendUrl, { timeoutMs = 30000 } = {}) {
  async function request(method, path, body) {
    const route = `/erudi${path}`;
    const response = await fetch(`${backendUrl}${route}`, {
      method,
      headers: body === undefined ? {} : { "Content-Type": "application/json" },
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
