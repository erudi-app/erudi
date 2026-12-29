import { describe, it, expect } from "vitest";
import { isMacPlatform, isSearchShortcut, searchShortcutLabel } from "./shortcuts";

const key = (init) => ({
  metaKey: false,
  ctrlKey: false,
  altKey: false,
  shiftKey: false,
  repeat: false,
  code: "KeyK",
  key: "k",
  ...init,
});

describe("the search shortcut", () => {
  it.each([
    ["⌘K", key({ metaKey: true }), true],
    ["Ctrl+K (the text fields' own)", key({ ctrlKey: true }), false],
    ["⌘K on a Cyrillic layout", key({ metaKey: true, key: "л" }), true],
    ["⌘K held down", key({ metaKey: true, repeat: true }), false],
    ["⇧⌘K", key({ metaKey: true, shiftKey: true }), false],
    ["⌥⌘K", key({ metaKey: true, altKey: true }), false],
    ["⌘J", key({ metaKey: true, code: "KeyJ", key: "j" }), false],
    ["K", key({}), false],
  ])("on macOS, %s opens the palette: %s", (_name, event, expected) => {
    expect(isSearchShortcut(event, "MacIntel")).toBe(expected);
  });

  it.each([
    ["Ctrl+K", key({ ctrlKey: true }), true],
    ["the Windows key and K", key({ metaKey: true }), false],
    ["Ctrl+K on a Greek layout", key({ ctrlKey: true, key: "κ" }), true],
    ["Ctrl+K held down", key({ ctrlKey: true, repeat: true }), false],
    ["Ctrl+Shift+K", key({ ctrlKey: true, shiftKey: true }), false],
  ])("on Windows and Linux, %s opens the palette: %s", (_name, event, expected) => {
    expect(isSearchShortcut(event, "Win32")).toBe(expected);
    expect(isSearchShortcut(event, "Linux x86_64")).toBe(expected);
  });

  it("is labelled for the platform", () => {
    expect(isMacPlatform("MacIntel")).toBe(true);
    expect(isMacPlatform("Win32")).toBe(false);
    expect(searchShortcutLabel("MacIntel")).toBe("⌘K");
    expect(searchShortcutLabel("Linux x86_64")).toBe("Ctrl+K");
  });
});
