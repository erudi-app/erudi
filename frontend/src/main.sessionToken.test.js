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
    // No other request to the backend from main.
    expect(source.match(/\bfetch\(/g)).toHaveLength(2);
  });

  it("is given to the app window only, over IPC", () => {
    expect(source).toMatch(
      /ipcMain\.handle\(\s*"backend:getSessionToken",\s*createSessionTokenHandler\(\{\s*token: sessionToken\.token,\s*isTrustedSender: \(event\) => isAppWindowEvent\(event, mainWindow\),/
    );
    expect(preload).toMatch(
      /getSessionToken: \(\) => ipcRenderer\.invoke\("backend:getSessionToken"\)/
    );
  });

  it("is never written to the log", () => {
    for (const line of source.split("\n")) {
      if (/\blog(Warn|Error)?\(/.test(line)) expect(line).not.toMatch(/sessionToken\.token/);
    }
  });
});
