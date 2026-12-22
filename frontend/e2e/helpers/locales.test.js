/**
 * The interface's own sentences, read from its locale files, so a spec
 * compares what the window shows in whatever language it speaks (the OS
 * locale of the machine, on a first launch).
 */
import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { localeText } from "./locales";

const read = (lang, ns) =>
  JSON.parse(
    fs.readFileSync(path.join(__dirname, "..", "..", "src", "locales", lang, `${ns}.json`), "utf8")
  );

describe("localeText", () => {
  it("reads a key of a namespace in the language asked for", () => {
    for (const lang of ["en", "fr", "es", "zh"]) {
      expect(localeText(lang, "chat:errors.generationFailed")).toBe(
        read(lang, "chat").errors.generationFailed
      );
    }
  });

  it("fills the placeholders it is given", () => {
    const text = localeText("en", "chat:curated.context_overflow", {
      prompt_tokens: 4097,
      context_tokens: 4096,
    });
    expect(text).toContain("about 4097 tokens; the window holds 4096");
    expect(text).not.toContain("{{");
  });

  it("refuses a placeholder left without a value", () => {
    expect(() => localeText("en", "chat:curated.context_overflow", { prompt_tokens: 1 })).toThrow(
      /context_tokens/
    );
  });

  it("refuses a key or a language the app does not have", () => {
    expect(() => localeText("en", "chat:errors.noSuchKey")).toThrow(/chat:errors.noSuchKey/);
    expect(() => localeText("xx", "chat:errors.generationFailed")).toThrow(/xx/);
  });
});
