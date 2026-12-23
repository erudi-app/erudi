/**
 * The window's console errors main.js writes to the app log.
 *
 * A window that stays empty often says why only in its console, so its errors
 * must reach the log in the shape the Diagnostics page reads, once each, and
 * never as a second record of a failure another writer already records.
 */
import { describe, it, expect, vi } from "vitest";

import {
  createRendererConsoleForwarder,
  MAX_CONSOLE_CHARS,
  rendererConsoleRecord,
} from "./rendererConsole";
import { detectLevel, parseAppLogRecords } from "./appLogTail";

const BUNDLE =
  "file:///C:/Users/someone/AppData/Local/Programs/erudi/resources/app.asar/.webpack/renderer/main_window/index.js";

const error = (message, extra = {}) => ({
  level: "error",
  message,
  sourceId: BUNDLE,
  lineNumber: 2,
  ...extra,
});

describe("rendererConsoleRecord", () => {
  it("writes an error in the shape the Diagnostics reader parses as ERROR", () => {
    const record = rendererConsoleRecord(error("Uncaught TypeError: x is not a function"));
    expect(record).toBe(
      "[renderer:console] ERROR Uncaught TypeError: x is not a function (index.js:2)"
    );
    expect(detectLevel(record)).toBe("ERROR");
    const [parsed] = parseAppLogRecords(`[2026-12-23T10:00:00.000Z] ${record}`);
    expect(parsed.level).toBe("ERROR");
  });

  it("names the source file without its folders, which carry the user's name", () => {
    const record = rendererConsoleRecord(error("boom"));
    expect(record).not.toContain("someone");
    expect(record).toMatch(/\(index\.js:2\)$/);
  });

  it("keeps a script the Content Security Policy refuses", () => {
    expect(
      rendererConsoleRecord(
        error(
          "Executing inline script violates the following Content Security Policy directive 'script-src 'self''."
        )
      )
    ).toContain("ERROR Executing inline script violates");
  });

  it("ignores what is not an error", () => {
    for (const level of ["info", "warning", "debug", undefined]) {
      expect(rendererConsoleRecord(error("something", { level }))).toBeNull();
    }
    expect(rendererConsoleRecord(null)).toBeNull();
    expect(rendererConsoleRecord(error(""))).toBeNull();
  });

  it("leaves the renderer logger's own lines to the bridge that already records them", () => {
    expect(rendererConsoleRecord(error("[renderer:uncaught] window.onerror: boom"))).toBeNull();
    expect(rendererConsoleRecord(error("[ApiClient] Request failed {...}"))).toBeNull();
  });

  it("leaves the policy's refusal of a remote image, which is by design", () => {
    expect(
      rendererConsoleRecord(
        error(
          "Loading the image 'https://example.com/a.png' violates the following Content Security Policy directive: \"img-src 'self' data:\"."
        )
      )
    ).toBeNull();
  });

  it("truncates an enormous message", () => {
    const record = rendererConsoleRecord(error("x".repeat(MAX_CONSOLE_CHARS + 10)));
    expect(record).toContain("... [+10]");
    expect(record.length).toBeLessThan(MAX_CONSOLE_CHARS + 80);
  });

  it("omits the location when the message has no source", () => {
    expect(rendererConsoleRecord(error("boom", { sourceId: "", lineNumber: undefined }))).toBe(
      "[renderer:console] ERROR boom"
    );
  });
});

describe("createRendererConsoleForwarder", () => {
  it("writes each distinct error once", () => {
    const write = vi.fn();
    const forward = createRendererConsoleForwarder(write);
    for (let i = 0; i < 50; i += 1) forward(error("Uncaught Error: loop"));
    forward(error("Uncaught Error: other"));
    forward({ level: "info", message: "hello" });
    expect(write.mock.calls.map(([text]) => text)).toEqual([
      "[renderer:console] ERROR Uncaught Error: loop (index.js:2)",
      "[renderer:console] ERROR Uncaught Error: other (index.js:2)",
    ]);
  });

  it("stops after its cap of distinct errors, saying so once", () => {
    const write = vi.fn();
    const forward = createRendererConsoleForwarder(write, { maxDistinct: 2 });
    for (let i = 0; i < 10; i += 1) forward(error(`error ${i}`));
    expect(write).toHaveBeenCalledTimes(3);
    const last = write.mock.calls[2][0];
    expect(last).toMatch(/^\[renderer:console\] WARN 2 distinct console errors recorded/);
    expect(detectLevel(last)).toBe("WARNING");
  });

  it("never throws, even when the log write does", () => {
    const forward = createRendererConsoleForwarder(() => {
      throw new Error("disk gone");
    });
    expect(() => forward(error("boom"))).not.toThrow();
    expect(() => forward(undefined)).not.toThrow();
  });
});
