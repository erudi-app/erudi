/**
 * @tailwindcss/forms draws its own focus on every text field and select: a
 * 1px blue ring and a blue border (colors.blue.600). The app's style sheet
 * draws them in the app's emerald instead. Checked on the compiled style
 * sheet: the override has to come after the plugin's rules to win.
 */
import { describe, it, expect } from "vitest";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const postcss = require("postcss");
const tailwindcss = require("tailwindcss");
const config = require("../tailwind.config.js");

const from = fileURLToPath(new URL("./index.css", import.meta.url));

async function compile() {
  const css = readFileSync(from, "utf8");
  const plugin = tailwindcss({ ...config, content: [{ raw: "", extension: "html" }] });
  return (await postcss([plugin]).process(css, { from })).root;
}

// The value the cascade leaves on a focused `element` for `property`, among
// the element's `:focus` rules (all of them one class and one element, so the
// last one written wins).
function lastFocusValue(root, element, property) {
  let value = null;
  root.walkRules((rule) => {
    const matches = rule.selectors.some(
      (selector) => selector === `${element}:focus` || selector.startsWith(`${element}:where(`)
    );
    if (!matches || !rule.selector.includes(":focus")) return;
    rule.walkDecls(property, (decl) => {
      value = decl.value;
    });
  });
  return value;
}

describe("the focus of fields and selects", () => {
  it.each(["input", "textarea", "select"])(
    "%s: emerald ring and border, never blue",
    async (el) => {
      const root = await compile();
      const emerald400 = "#34d399";
      expect(lastFocusValue(root, el, "--tw-ring-color")).toBe(emerald400);
      expect(lastFocusValue(root, el, "border-color")).toBe(emerald400);
    }
  );
});
