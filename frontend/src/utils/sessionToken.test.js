import { describe, it, expect, vi } from "vitest";
import { pathToFileURL } from "node:url";
import {
  SESSION_TOKEN_ENV,
  appPageMatcher,
  createSessionTokenHandler,
  isSessionToken,
  mintSessionToken,
  resolveSessionToken,
} from "./sessionToken.js";

const DEV_TOKEN = "d".repeat(43);

describe("mintSessionToken", () => {
  it("draws 32 random bytes and writes them in base64url", () => {
    const random = vi.fn((n) => Buffer.alloc(n, 0xfb));
    const token = mintSessionToken(random);
    expect(random).toHaveBeenCalledWith(32);
    expect(token).toBe(Buffer.alloc(32, 0xfb).toString("base64url"));
    expect(token).toHaveLength(43);
    expect(token).toMatch(/^[A-Za-z0-9_-]+$/);
  });

  it("mints a different token each time from the system's randomness", () => {
    const a = mintSessionToken();
    const b = mintSessionToken();
    expect(isSessionToken(a)).toBe(true);
    expect(a).not.toBe(b);
  });
});

describe("isSessionToken", () => {
  it("accepts what the backend accepts and nothing else", () => {
    expect(isSessionToken("a".repeat(32))).toBe(true);
    expect(isSessionToken("a-b_C9".repeat(10))).toBe(true);
    expect(isSessionToken("a".repeat(31))).toBe(false);
    expect(isSessionToken("a".repeat(513))).toBe(false);
    expect(isSessionToken("+/=".repeat(15))).toBe(false);
    expect(isSessionToken("a b".repeat(15))).toBe(false);
    expect(isSessionToken(undefined)).toBe(false);
  });
});

describe("resolveSessionToken", () => {
  const mint = () => "m".repeat(43);

  it("mints its own in a packaged app, whatever the environment says", () => {
    // A release (or a smoke build) never takes a token from outside: nothing
    // can pin the token of a running packaged app.
    const env = { [SESSION_TOKEN_ENV]: DEV_TOKEN };
    expect(resolveSessionToken({ isPackaged: true, env, mint })).toEqual({
      token: "m".repeat(43),
      source: "minted",
      warning: null,
    });
  });

  it("takes the developer's token in a development run", () => {
    const env = { [SESSION_TOKEN_ENV]: DEV_TOKEN };
    expect(resolveSessionToken({ isPackaged: false, env, mint })).toEqual({
      token: DEV_TOKEN,
      source: "environment",
      warning: null,
    });
  });

  it("mints one and warns when a development run has none", () => {
    const resolved = resolveSessionToken({ isPackaged: false, env: {}, mint });
    expect(resolved.token).toBe("m".repeat(43));
    expect(resolved.warning).toContain(`${SESSION_TOKEN_ENV} is not set`);
  });

  it("refuses a malformed development token and never quotes it", () => {
    const env = { [SESSION_TOKEN_ENV]: "too-short" };
    const resolved = resolveSessionToken({ isPackaged: false, env, mint });
    expect(resolved.token).toBe("m".repeat(43));
    expect(resolved.warning).toContain("is malformed");
    expect(resolved.warning).not.toContain("too-short");
  });
});

describe("appPageMatcher", () => {
  const index =
    process.platform === "win32"
      ? "C:\\Program Files\\Erudi\\index.html"
      : "/opt/Erudi app/index.html";
  const indexUrl = pathToFileURL(index).href;

  it("knows the packaged app's own page, on any of its routes", () => {
    const isApp = appPageMatcher({
      isPackaged: true,
      indexPath: index,
      devUrl: "http://localhost:3000/",
    });
    expect(isApp(indexUrl)).toBe(true);
    expect(isApp(`${indexUrl}#/erudi/conversations/4`)).toBe(true);
    expect(isApp(`${indexUrl}?x=1#/erudi/chat`)).toBe(true);
  });

  it("refuses any other page in a packaged app, the dev server's included", () => {
    const isApp = appPageMatcher({
      isPackaged: true,
      indexPath: index,
      devUrl: "http://localhost:3000/",
    });
    for (const url of [
      "https://evil.example/",
      "http://localhost:3000/",
      pathToFileURL(index.replace("index.html", "other.html")).href,
      "file:///etc/passwd",
      "about:blank",
      "",
      undefined,
      "not a url",
    ]) {
      expect(isApp(url)).toBe(false);
    }
  });

  it("takes the dev server's page in a development run, and nothing else", () => {
    const isApp = appPageMatcher({
      isPackaged: false,
      indexPath: index,
      devUrl: "http://localhost:3000/",
    });
    expect(isApp("http://localhost:3000/#/erudi/chat")).toBe(true);
    expect(isApp("http://localhost:3001/")).toBe(false);
    expect(isApp("http://127.0.0.1:3000/")).toBe(false);
    expect(isApp(indexUrl)).toBe(false);
  });

  it("reads a drive letter in any case on Windows", () => {
    const isApp = appPageMatcher({
      isPackaged: true,
      indexPath: "C:\\Erudi\\index.html",
      devUrl: "http://localhost:3000/",
      platform: "win32",
      // What pathToFileURL answers on Windows (the test may run elsewhere).
      toFileUrl: () => new URL("file:///C:/Erudi/index.html"),
    });
    expect(isApp("file:///c:/Erudi/index.html#/erudi/chat")).toBe(true);
    expect(isApp("file:///C:/Erudi/other.html")).toBe(false);
  });
});

describe("createSessionTokenHandler", () => {
  const handler = createSessionTokenHandler({
    token: DEV_TOKEN,
    isTrustedSender: (event) => event.trusted,
    isAppPage: (url) => url === "file:///app/index.html",
  });

  it("answers the app window showing the app's page", () => {
    expect(handler({ trusted: true, senderFrame: { url: "file:///app/index.html" } })).toBe(
      DEV_TOKEN
    );
  });

  it("answers nobody else: another window, or the app window showing another page", () => {
    expect(handler({ trusted: false, senderFrame: { url: "file:///app/index.html" } })).toBeNull();
    expect(handler({ trusted: true, senderFrame: { url: "https://evil.example/" } })).toBeNull();
    expect(handler({ trusted: true, senderFrame: null })).toBeNull();
  });
});
