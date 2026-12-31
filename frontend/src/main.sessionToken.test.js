/**
 * The local API's session token in the main process (#89).
 *
 * main.js runs in the Electron main process and cannot be imported here, so
 * the wiring is read from the source text; the behaviour is tested in
 * utils/sessionToken.test.js and utils/backendSpawn.test.js.
 */
import { describe, it, expect } from "vitest";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const source = readFileSync(fileURLToPath(new URL("./main.js", import.meta.url)), "utf8");
const preload = readFileSync(fileURLToPath(new URL("./preload.js", import.meta.url)), "utf8");

describe("the launch's session token", () => {
  it("is resolved once, from whether the app is packaged", () => {
    expect(source.match(/resolveSessionToken\(/g)).toHaveLength(1);
    expect(source).toMatch(
      /resolveSessionToken\(\{ isPackaged: app\.isPackaged, env: process\.env \}\)/
    );
  });

  it("leaves main's own environment, so nothing main starts inherits it", () => {
    expect(source).toMatch(/delete process\.env\[SESSION_TOKEN_ENV\];/);
  });

  it("goes to the backend through its environment, never its argv", () => {
    expect(source).toMatch(
      /buildBackendEnv\(process\.env, \{[^}]*sessionToken: sessionToken\.token/
    );
    const spawnCall = source.slice(source.indexOf("backendProcess = spawn("));
    const argv = spawnCall.slice(0, spawnCall.indexOf("buildBackendSpawnOptions"));
    expect(argv).not.toMatch(/sessionToken|SESSION/);
  });

  it("rides on every request main makes to the backend", () => {
    const healthFetches = source.match(/fetch\([^)]*\/erudi\/health\/`,\s*\{[^}]*\}/g) ?? [];
    expect(healthFetches).toHaveLength(1);
    expect(healthFetches[0]).toMatch(/headers: backendRequestHeaders/);
    expect(source).toMatch(
      /fetchFn: \(url\) => fetch\(url, \{ headers: backendRequestHeaders \}\)/
    );
    // "Open the folder" reads the folder's path itself (utils/openWorkdir.js).
    expect(source).toMatch(
      /conversations\/\$\{id\}\/workdir`,\s*\{\s*headers: backendRequestHeaders,?\s*\}/
    );
    // The Memory card's "Open the folder" asks it to make the folder.
    expect(source).toMatch(
      /\/erudi\/memory\/folder\$\{query\}`,\s*\{\s*method: "POST",\s*headers: backendRequestHeaders,?\s*\}/
    );
    // Clear All Data has it delete the keys of the credential store.
    expect(source).toMatch(
      /\/erudi\/secrets\/`,\s*\{\s*method: "DELETE",\s*headers: backendRequestHeaders,/
    );
    // The Skills card's, too.
    expect(source).toMatch(
      /\/erudi\/skills\/folder`,\s*\{\s*method: "POST",\s*headers: backendRequestHeaders,?\s*\}/
    );
    // No other request to the backend from main.
    expect(source.match(/\bfetch\(/g)).toHaveLength(6);
  });

  it("is given to the app window only, over IPC, while it shows the app's page", () => {
    expect(source).toMatch(
      /ipcMain\.handle\(\s*"backend:getSessionToken",\s*createSessionTokenHandler\(\{\s*token: sessionToken\.token,\s*isTrustedSender: \(event\) => isAppWindowEvent\(event, mainWindow\),\s*isAppPage: appPageMatcher\(\{\s*isPackaged: app\.isPackaged,\s*indexPath: MAIN_WINDOW_RENDERER_INDEX,\s*devUrl: RENDERER_DEV_URL,/
    );
    expect(preload).toMatch(
      /getSessionToken: \(\) => ipcRenderer\.invoke\("backend:getSessionToken"\)/
    );
  });

  // Still a reading of the source (main.js cannot run here): every call that
  // writes a record, its whole argument list across lines, must not name
  // anything that holds the token: the token itself, the resolved object, the
  // headers main sends, the backend's environment.
  const TOKEN_HOLDERS = /\bsessionToken\b(?!\.warning\b)|\bbackendRequestHeaders\b|\bbackendEnv\b/;

  function callArguments(text, start) {
    let depth = 0;
    for (let i = start; i < text.length; i++) {
      if (text[i] === "(") depth += 1;
      else if (text[i] === ")" && --depth === 0) return text.slice(start, i + 1);
    }
    return text.slice(start);
  }

  function loggingCalls(text) {
    const calls = [];
    const call = /\b(?:log|logWarn|logError|console\.(?:log|info|warn|error|debug))\s*\(/g;
    for (let match = call.exec(text); match; match = call.exec(text)) {
      calls.push(callArguments(text, match.index + match[0].length - 1));
    }
    return calls;
  }

  it("is never in what main logs", () => {
    const calls = loggingCalls(source);
    expect(calls.length).toBeGreaterThan(50); // the scan reads main's records
    expect(calls.filter((args) => TOKEN_HOLDERS.test(args))).toEqual([]);
  });

  it("the scan above would see a record that names a holder", () => {
    for (const bad of [
      "log(`env: ${JSON.stringify(backendEnv)}`)",
      "logWarn(\n  'headers',\n  backendRequestHeaders\n)",
      "console.log(sessionToken)",
      "log(sessionToken.token)",
    ]) {
      expect(loggingCalls(bad).some((args) => TOKEN_HOLDERS.test(args))).toBe(true);
    }
    expect(loggingCalls("logWarn(sessionToken.warning)").some((a) => TOKEN_HOLDERS.test(a))).toBe(
      false
    );
  });
});
