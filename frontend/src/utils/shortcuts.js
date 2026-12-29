import i18n from "../i18n";

/** Whether the app runs on macOS, where shortcuts take ⌘ instead of Ctrl. */
export function isMacPlatform(platform = globalThis.navigator?.platform ?? "") {
  return /mac/i.test(platform);
}

/**
 * Whether a keydown is the search palette's shortcut: ⌘K on macOS, Ctrl+K
 * elsewhere (either modifier is accepted), without Shift or Alt.
 */
export function isSearchShortcut(event) {
  return (
    (event.metaKey || event.ctrlKey) &&
    !event.altKey &&
    !event.shiftKey &&
    typeof event.key === "string" &&
    event.key.toLowerCase() === "k"
  );
}

/** The search shortcut as the sidebar shows it: "⌘K" on macOS, "Ctrl+K" elsewhere. */
export function searchShortcutLabel(platform) {
  return isMacPlatform(platform)
    ? i18n.t("common:nav.searchShortcutMac")
    : i18n.t("common:nav.searchShortcut");
}
