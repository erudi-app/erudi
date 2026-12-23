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
  withoutFolders,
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

  it("tests only the prefix of the image refusal: a model-written URL may hold a quote", () => {
    expect(
      rendererConsoleRecord(
        error("Loading the image 'https://example.com/it's.png' violates the following ...")
      )
    ).toBeNull();
    // Not the refusal's prefix: kept.
    expect(rendererConsoleRecord(error("Loading the image failed"))).toContain("ERROR");
  });

  it("leaves Electron's own messages out: the preload's failure is main's record", () => {
    for (const sourceId of ["node:electron/js2c/sandbox_bundle", "electron/js2c/renderer_init"]) {
      expect(
        rendererConsoleRecord(
          error("Unable to load preload script: C:\\Users\\someone\\preload.js", { sourceId })
        )
      ).toBeNull();
      expect(rendererConsoleRecord(error("Error: preload exploded", { sourceId }))).toBeNull();
    }
  });

  it("reduces the paths in the message to their file names", () => {
    const record = rendererConsoleRecord(
      error(
        `Uncaught SyntaxError: Unexpected token (at ${BUNDLE}:2:10)\n` +
          "    at C:\\Users\\someone\\AppData\\Local\\erudi\\x.js:1:2\n" +
          "    at /home/someone/.local/erudi/y.js:3:4"
      )
    );
    expect(record).not.toContain("someone");
    expect(record).toContain("(at index.js:2:10)");
    expect(record).toContain("at x.js:1:2");
    expect(record).toContain("at y.js:3:4");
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

describe("withoutFolders", () => {
  it("keeps the file name of a file URL and of a Windows or home path", () => {
    expect(withoutFolders("see file:///C:/Users/a%20b/app/index.js:2")).toBe("see index.js:2");
    expect(withoutFolders("at C:\\Users\\a\\x.js and D:/data/y.log")).toBe("at x.js and y.log");
    expect(withoutFolders("/Users/a/Library/z.txt, /home/b/w.js, /tmp/.mount_x/q.js")).toBe(
      "z.txt, w.js, q.js"
    );
  });

  it("leaves the app's own routes and web URLs alone", () => {
    const text = "GET /erudi/llms/loaded failed; see https://react.dev/errors/418?args[]=x";
    expect(withoutFolders(text)).toBe(text);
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

  it("keeps the logger's lines once the preload failed, until the bridge is heard from", () => {
    // Without the preload there is no bridge: the logger's console line is
    // then the only trace of what it recorded (an uncaught error included).
    const write = vi.fn();
    const forward = createRendererConsoleForwarder(write);
    const line = error("[renderer:uncaught] window.onerror: Uncaught Error: boom");
    forward(line);
    expect(write).not.toHaveBeenCalled();
    forward.preloadFailed();
    forward(line);
    expect(write).toHaveBeenCalledWith(
      "[renderer:console] ERROR [renderer:uncaught] window.onerror: Uncaught Error: boom (index.js:2)"
    );
    // A preload that failed after it exposed the bridge: the bridge writes
    // the lines again, and the forwarder leaves them to it.
    forward.bridgeReached();
    forward(error("[ApiClient] another"));
    expect(write).toHaveBeenCalledTimes(1);
  });

  it("never throws, even when the log write does", () => {
    const forward = createRendererConsoleForwarder(() => {
      throw new Error("disk gone");
    });
    expect(() => forward(error("boom"))).not.toThrow();
    expect(() => forward(undefined)).not.toThrow();
  });
});
