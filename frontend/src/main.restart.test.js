/**
 * One backend restart at a time.
 *
 * `backend:restart` stops the backend and spawns a new one without waiting for
 * it. Two calls in a row (a double click on an engine switch) would each spawn
 * one, and the two backends would fight over the embedded PostgreSQL data
 * directory. The handler is single-flight: a call made while a restart runs
 * gets that restart's promise. main.js runs in the Electron main process and
 * cannot be imported here, so the wiring is read from the source text; the
 * behaviour is tested in utils/singleFlight.test.js.
 */
import { describe, it, expect } from "vitest";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const source = readFileSync(fileURLToPath(new URL("./main.js", import.meta.url)), "utf8");

describe("backend:restart", () => {
  it("is registered through a single-flight wrapper", () => {
    expect(source).toMatch(/require\("\.\/utils\/singleFlight"\)/);
    expect(source).toMatch(/ipcMain\.handle\(\s*"backend:restart",\s*singleFlight\(/);
  });
});

describe("stopping the backend (#817)", () => {
  it("waits the shared budget on every path: restart, Clear All Data, quit", () => {
    const calls = source.match(/gracefulShutdown\(backendProcess, \{[^}]*\}\)/g) ?? [];
    expect(calls).toHaveLength(3);
    // No path shortens the wait the backend's own bounds are checked against
    // (utils/backendShutdown.js, backend/tests/fixtures/shutdown_budget.json).
    calls.forEach((call) => expect(call).not.toMatch(/timeoutMs/));
  });

  it("hides the window at quit before it waits for the backend", () => {
    const beforeQuit = source.slice(source.indexOf('app.on("before-quit"'));
    expect(beforeQuit.indexOf("mainWindow.hide()")).toBeGreaterThan(-1);
    expect(beforeQuit.indexOf("mainWindow.hide()")).toBeLessThan(
      beforeQuit.indexOf("gracefulShutdown(")
    );
  });
});

describe("a backend stopped for a quit or Clear All Data (#817)", () => {
  const block = (start, end) => {
    const from = source.indexOf(start);
    expect(from).toBeGreaterThan(-1);
    return source.slice(from, end ? source.indexOf(end, from) : undefined);
  };

  it("tells the window first, so its queue holds and nothing is announced", () => {
    expect(block("function announceBackendStopping", "\n}\n")).toMatch(
      /sendBackendEvent\(\{ event: "backend_stopping" \}\)/
    );
    const quit = block('app.on("before-quit"', "gracefulShutdown(");
    expect(quit).toMatch(/announceBackendStopping\(\);/);
    const clearAll = block("stopBackend: async () => {", "gracefulShutdown(");
    expect(clearAll).toMatch(/announceBackendStopping\(\);/);
  });

  it("forwards no ready event of a backend once it quits", () => {
    const forwarding = block('backendProcess.stdout.on("data"', "webContents.send(");
    expect(forwarding).toMatch(/!\(shuttingDown && event\.event === "ready"\)/);
  });

  it("ignores the window's answer-ended and unseen signals while it quits", () => {
    for (const channel of ["attention:answer-ended", "attention:set-unseen"]) {
      const handler = block(`ipcMain.on("${channel}"`, "});");
      expect(handler).toMatch(/if \(shuttingDown\) return;/);
    }
  });

  it("does not show the hidden window again when a second launch comes during a quit", () => {
    const handler = block('app.on("second-instance"', "\n});");
    const guard = handler.indexOf("if (shuttingDown)");
    expect(guard).toBeGreaterThan(-1);
    expect(guard).toBeLessThan(handler.indexOf("mainWindow.show()"));
  });
});
