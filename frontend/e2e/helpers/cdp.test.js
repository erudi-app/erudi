/**
 * The CDP helpers against a fake DevTools endpoint (plain HTTP `/json/version`)
 * and a fake `chromium` whose browser grows its page late, the way Electron's
 * window appears after the DevTools port is already open.
 */
import { afterEach, describe, expect, it } from "vitest";
import http from "node:http";
import { connectToApp, pickAppPage, waitForDevTools } from "./cdp";

const ELECTRON_UA = "Mozilla/5.0 Chrome/138.0 Electron/44.10.0 Safari/537.36";

let servers = [];

function serve(handler) {
  return new Promise((resolve) => {
    const server = http.createServer(handler);
    servers.push(server);
    server.listen(0, "127.0.0.1", () => resolve(`http://127.0.0.1:${server.address().port}`));
  });
}

function json(res, status, payload) {
  res.writeHead(status, { "Content-Type": "application/json" });
  res.end(JSON.stringify(payload));
}

afterEach(async () => {
  await Promise.all(servers.map((s) => new Promise((resolve) => s.close(resolve))));
  servers = [];
});

const page = (url) => ({ url: () => url });
const RENDERER = "file:///opt/Erudi/resources/app.asar/.webpack/renderer/main_window/index.html";

describe("waitForDevTools", () => {
  it("answers the version of an Electron DevTools endpoint", async () => {
    const url = await serve((req, res) =>
      req.url === "/json/version"
        ? json(res, 200, { Browser: "Chrome/138.0", "User-Agent": ELECTRON_UA })
        : json(res, 404, {})
    );
    const version = await waitForDevTools(url, { timeoutMs: 5000 });
    expect(version["User-Agent"]).toContain("Electron/");
  });

  it("waits for an endpoint that comes up late", async () => {
    let up = false;
    setTimeout(() => (up = true), 300);
    const url = await serve((req, res) =>
      up ? json(res, 200, { "User-Agent": ELECTRON_UA }) : json(res, 503, {})
    );
    const started = Date.now();
    await waitForDevTools(url, { timeoutMs: 5000, intervalMs: 50 });
    expect(Date.now() - started).toBeGreaterThanOrEqual(250);
  });

  it("refuses a browser that is not Electron", async () => {
    const url = await serve((req, res) =>
      json(res, 200, { "User-Agent": "Mozilla/5.0 Chrome/138.0 Safari/537.36" })
    );
    await expect(waitForDevTools(url, { timeoutMs: 400, intervalMs: 50 })).rejects.toThrow(
      /not an Electron/
    );
  });

  it("gives up when nothing listens", async () => {
    await expect(
      waitForDevTools("http://127.0.0.1:1", { timeoutMs: 300, intervalMs: 50 })
    ).rejects.toThrow(/DevTools endpoint/);
  });
});

describe("pickAppPage", () => {
  it("picks the renderer and never a DevTools or blank page", () => {
    const app = page(`${RENDERER}#/erudi/models`);
    expect(pickAppPage([page("devtools://devtools/bundled/inspector.html"), app])).toBe(app);
    expect(pickAppPage([page("about:blank"), page(RENDERER)]).url()).toBe(RENDERER);
    expect(pickAppPage([page("devtools://x"), page("about:blank")])).toBeNull();
    expect(pickAppPage([])).toBeNull();
  });

  it("prefers the page already routed inside the app", () => {
    const loading = page(RENDERER);
    const routed = page(`${RENDERER}#/erudi/chat`);
    expect(pickAppPage([loading, routed])).toBe(routed);
  });
});

function fakeChromium({ pagesAfterMs = 0, urls = [RENDERER] } = {}) {
  const created = Date.now();
  const calls = { connected: [], options: [], closed: 0 };
  const browser = {
    contexts: () => [
      { pages: () => (Date.now() - created >= pagesAfterMs ? urls.map((u) => page(u)) : []) },
    ],
    close: async () => {
      calls.closed += 1;
    },
  };
  return {
    calls,
    chromium: {
      connectOverCDP: async (endpoint, options) => {
        calls.connected.push(endpoint);
        calls.options.push(options);
        return browser;
      },
    },
    browser,
  };
}

describe("connectToApp", () => {
  it("connects over CDP and waits for the app window", async () => {
    const url = await serve((req, res) => json(res, 200, { "User-Agent": ELECTRON_UA }));
    const fake = fakeChromium({ pagesAfterMs: 200 });
    const { browser, page: found } = await connectToApp(fake.chromium, url, {
      timeoutMs: 5000,
      intervalMs: 20,
    });
    expect(fake.calls.connected).toEqual([url]);
    // The app runs on this machine: Playwright hands the window file paths
    // (setInputFiles), which Electron resolves, instead of uploading copies.
    expect(fake.calls.options[0]).toMatchObject({ isLocal: true });
    expect(browser).toBe(fake.browser);
    expect(found.url()).toBe(RENDERER);
  });

  it("holds its whole wait to one budget, the connection included", async () => {
    // The DevTools endpoint answers late and no window ever appears: the
    // three phases share the budget, so the failure (with the pages seen)
    // comes before the fixture's own timeout would hide it.
    let up = false;
    setTimeout(() => (up = true), 300);
    const url = await serve((req, res) =>
      up ? json(res, 200, { "User-Agent": ELECTRON_UA }) : json(res, 503, {})
    );
    const fake = fakeChromium({ urls: ["about:blank"] });
    const seenTimeouts = [];
    const chromium = {
      connectOverCDP: async (endpoint, options) => {
        seenTimeouts.push(options?.timeout);
        return fake.chromium.connectOverCDP(endpoint);
      },
    };
    const started = Date.now();
    const error = await connectToApp(chromium, url, { timeoutMs: 900, intervalMs: 20 }).catch(
      (e) => e
    );
    const elapsed = Date.now() - started;
    expect(error.message).toMatch(/pages seen: \["about:blank"\]/);
    expect(elapsed).toBeLessThan(900 + 400);
    expect(seenTimeouts).toHaveLength(1);
    expect(seenTimeouts[0]).toBeGreaterThan(0);
    expect(seenTimeouts[0]).toBeLessThanOrEqual(900 - 250);
  });

  it("fails within its budget when the DevTools endpoint never answers", async () => {
    const started = Date.now();
    await expect(
      connectToApp(fakeChromium().chromium, "http://127.0.0.1:1", {
        timeoutMs: 400,
        intervalMs: 20,
      })
    ).rejects.toThrow(/DevTools endpoint/);
    expect(Date.now() - started).toBeLessThan(400 + 2500); // a refused connect: ~2 s on Windows
  });

  it("disconnects and names what it saw when no app window appears", async () => {
    const url = await serve((req, res) => json(res, 200, { "User-Agent": ELECTRON_UA }));
    const fake = fakeChromium({ urls: ["devtools://devtools/inspector.html"] });
    await expect(
      connectToApp(fake.chromium, url, { timeoutMs: 300, intervalMs: 20 })
    ).rejects.toThrow(/devtools:\/\/devtools\/inspector\.html/);
    expect(fake.calls.closed).toBe(1);
  });
});
