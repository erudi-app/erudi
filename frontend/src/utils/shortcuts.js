import i18n from "../i18n";

/** Whether the app runs on macOS, where shortcuts take ⌘ instead of Ctrl. */
export function isMacPlatform(platform = globalThis.navigator?.platform ?? "") {
  return /mac/i.test(platform);
}

/**
 * Whether a keydown is the search palette's shortcut: ⌘K on macOS (Ctrl+K
 * stays the text fields' "delete to the end of the line" there), Ctrl+K
 * elsewhere, without Shift or Alt. The physical K key whatever the keyboard
 * layout (`code`), and a held key opens it once (no repeats).
 */
export function isSearchShortcut(event, platform) {
  const mac = isMacPlatform(platform);
  return (
    event.code === "KeyK" &&
    !event.repeat &&
    !event.altKey &&
    !event.shiftKey &&
    (mac ? event.metaKey && !event.ctrlKey : event.ctrlKey && !event.metaKey)
  );
}

/** The search shortcut as the sidebar shows it: "⌘K" on macOS, "Ctrl+K" elsewhere. */
export function searchShortcutLabel(platform) {
  return isMacPlatform(platform)
    ? i18n.t("common:nav.searchShortcutMac")
    : i18n.t("common:nav.searchShortcut");
}
