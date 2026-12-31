import fs from "node:fs";
import path from "node:path";
import { expect, it } from "vitest";

const files = fs
  .readdirSync(__dirname, { recursive: true })
  .filter((file) => /\.jsx?$/.test(file) && !/\.test\.jsx?$/.test(file));

// Tailwind 3 writes no rule for `border-[var(--x)]/40`: a border then takes the
// text's color. A shade of a variable is color-mix(in_srgb,var(--x)_40%,transparent).
it("no class asks for the opacity of a color variable", () => {
  expect(files.length).toBeGreaterThan(100);
  const wrong = files.filter((file) =>
    /-\[(?:color:)?var\(--[\w-]+\)\]\/\d/.test(fs.readFileSync(path.join(__dirname, file), "utf8"))
  );
  expect(wrong).toEqual([]);
});
