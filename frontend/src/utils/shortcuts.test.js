import { describe, it, expect } from "vitest";
import { isMacPlatform, isSearchShortcut, searchShortcutLabel } from "./shortcuts";

const key = (init) => ({ metaKey: false, ctrlKey: false, altKey: false, shiftKey: false, ...init });

describe("the search shortcut", () => {
  it.each([
    [key({ metaKey: true, key: "k" }), true],
    [key({ ctrlKey: true, key: "k" }), true],
    [key({ ctrlKey: true, key: "K" }), true],
    [key({ key: "k" }), false],
    [key({ metaKey: true, shiftKey: true, key: "k" }), false],
    [key({ ctrlKey: true, altKey: true, key: "k" }), false],
    [key({ ctrlKey: true, key: "j" }), false],
  ])("%o is the shortcut: %s", (event, expected) => {
    expect(isSearchShortcut(event)).toBe(expected);
  });

  it("is labelled for the platform", () => {
    expect(isMacPlatform("MacIntel")).toBe(true);
    expect(isMacPlatform("Win32")).toBe(false);
    expect(searchShortcutLabel("MacIntel")).toBe("⌘K");
    expect(searchShortcutLabel("Linux x86_64")).toBe("Ctrl+K");
  });
});
