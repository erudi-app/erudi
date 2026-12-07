import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import { BACKEND_SHUTDOWN_GRACE_MS, gracefulShutdown } from "./backendShutdown.js";

// The budget the backend is checked against too
// (backend/tests/test_shutdown_budget.py): Electron's wait before the hard
// kill is longer than the backend can take to stop on its own (#817).
const BUDGET = JSON.parse(
  fs.readFileSync(
    fileURLToPath(new URL("../../../backend/tests/fixtures/shutdown_budget.json", import.meta.url)),
    "utf8"
  )
);

// A minimal stand-in for a child_process: an EventEmitter (so once("exit") /
// emit("exit") work) with a spyable stdin.end() and an exitCode field.
function makeFakeProc({ exitCode = null } = {}) {
  const proc = new EventEmitter();
  proc.exitCode = exitCode;
  proc.stdin = { end: vi.fn() };
  return proc;
}

describe("gracefulShutdown", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("resolves 'graceful' when the child exits before the timeout (no kill)", async () => {
    const proc = makeFakeProc();
    const killFn = vi.fn();

    const p = gracefulShutdown(proc, { killFn });
    // stdin is closed to trigger the launcher's EOF watcher.
    expect(proc.stdin.end).toHaveBeenCalledTimes(1);

    // Child exits on its own well within the grace period.
    proc.emit("exit", 0, null);

    await expect(p).resolves.toBe("graceful");
    expect(killFn).not.toHaveBeenCalled();
  });

  it("hard-kills and resolves 'forced' when the child overruns the timeout", async () => {
    const proc = makeFakeProc();
    const killFn = vi.fn();

    const p = gracefulShutdown(proc, { timeoutMs: 8000, killFn });
    expect(killFn).not.toHaveBeenCalled();

    await vi.advanceTimersByTimeAsync(8000);

    await expect(p).resolves.toBe("forced");
    expect(killFn).toHaveBeenCalledTimes(1);
    expect(killFn).toHaveBeenCalledWith(proc);
  });

  it("resolves 'noop' for a null process", async () => {
    const killFn = vi.fn();
    await expect(gracefulShutdown(null, { killFn })).resolves.toBe("noop");
    expect(killFn).not.toHaveBeenCalled();
  });

  it("resolves without killing when the process already exited", async () => {
    const proc = makeFakeProc({ exitCode: 0 });
    const killFn = vi.fn();

    const p = gracefulShutdown(proc, { killFn });
    // No wait needed: it exited already, so stdin is never touched either.
    expect(proc.stdin.end).not.toHaveBeenCalled();

    await expect(p).resolves.toBe("graceful");
    expect(killFn).not.toHaveBeenCalled();
  });
});

describe("the shutdown budget shared with the backend", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("waits the table's grace before the hard kill", () => {
    expect(BACKEND_SHUTDOWN_GRACE_MS).toBe(BUDGET.electron.backend_shutdown_grace_ms);
  });

  it("gives the backend more time than its own outer bound, with a margin", () => {
    const { stdin_poll_seconds, shutdown_hard_limit_seconds, exit_grace_seconds } = BUDGET.backend;
    const backendOuterBoundMs =
      (stdin_poll_seconds + shutdown_hard_limit_seconds + exit_grace_seconds) * 1000;
    expect(BACKEND_SHUTDOWN_GRACE_MS).toBeGreaterThanOrEqual(backendOuterBoundMs + 2000);
  });

  it("never kills before the grace by default, even past the old 8 s", async () => {
    const proc = makeFakeProc();
    const killFn = vi.fn();

    const p = gracefulShutdown(proc, { killFn });
    await vi.advanceTimersByTimeAsync(BACKEND_SHUTDOWN_GRACE_MS - 1);
    expect(killFn).not.toHaveBeenCalled();

    // A backend that ends its own shutdown in time is never killed.
    proc.emit("exit", 0, null);
    await expect(p).resolves.toBe("graceful");
    await vi.advanceTimersByTimeAsync(10);
    expect(killFn).not.toHaveBeenCalled();
  });

  it("kills a backend that is still there once the grace is over", async () => {
    const proc = makeFakeProc();
    const killFn = vi.fn();

    const p = gracefulShutdown(proc, { killFn });
    await vi.advanceTimersByTimeAsync(BACKEND_SHUTDOWN_GRACE_MS);

    await expect(p).resolves.toBe("forced");
    expect(killFn).toHaveBeenCalledTimes(1);
  });
});
