import { describe, it, expect, vi } from "vitest";
import {
  SESSION_TOKEN_ENV,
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

describe("createSessionTokenHandler", () => {
  it("answers the app window only", () => {
    const handler = createSessionTokenHandler({
      token: DEV_TOKEN,
      isTrustedSender: (event) => event.trusted,
    });
    expect(handler({ trusted: true })).toBe(DEV_TOKEN);
    expect(handler({ trusted: false })).toBeNull();
  });
});
