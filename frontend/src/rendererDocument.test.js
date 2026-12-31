/**
 * The packaged window's document: the renderer build copies public/index.html
 * next to its bundle, byte for byte, and main.js loads it over file://.
 *
 * The compile below takes the renderer configuration's own rules and only its
 * HTML entry, so it checks the wiring without building the app.
 */
// @vitest-environment node
import { describe, it, expect, afterAll } from "vitest";
import { createRequire } from "node:module";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const webpack = require("webpack");
const renderer = require("../webpack.config.js").find((config) => config.name === "renderer");

const root = fileURLToPath(new URL("..", import.meta.url));
const template = readFileSync(path.join(root, "public/index.html"), "utf8");
const out = mkdtempSync(path.join(tmpdir(), "erudi-document-"));

afterAll(() => rmSync(out, { recursive: true, force: true }));

const compile = (config) =>
  new Promise((resolve, reject) => {
    webpack(config, (error, stats) => {
      if (error) reject(error);
      else if (stats.hasErrors()) reject(new Error(stats.toString("errors-only")));
      else resolve(stats);
    });
  });

describe("renderer document", () => {
  it("is emitted as index.html beside the bundle", async () => {
    const entry = renderer.entry.filter((file) => file.endsWith(".html"));
    expect(entry).toEqual(["./public/index.html"]);

    await compile({ ...renderer, context: root, entry, output: { path: out }, devtool: false });

    expect(readFileSync(path.join(out, "index.html"), "utf8")).toBe(template);
  });

  it("runs the bundle once the root elements exist", () => {
    const script = template.indexOf('<script src="index.js"></script>');
    expect(script).toBeGreaterThan(template.indexOf('<div id="modal-root">'));
  });
});
