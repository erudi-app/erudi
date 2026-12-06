import { useEffect, useRef } from "react";

// Escape is a reflex key: it stops the answer only when nothing else in the
// window claims it. One page-level listener on `window`, the last stop of a
// bubbling key (so the slash drop-up, a picker, a menu or a modal that handled
// the key, on the element or on `document`, has already marked it
// `defaultPrevented`) and a few structural checks for what cannot mark it:
// an open dialog, a field that is not the composer, a listbox or menu.
const FIELDS = "input, textarea, select, [contenteditable=''], [contenteditable='true']";
const POPUPS = "[role='listbox'], [role='menu'], [role='menuitem'], [role='option']";

function escapeIsFree(event) {
  if (event.defaultPrevented || event.isComposing || event.keyCode === 229) {
    return false;
  }
  if (document.querySelector("[aria-modal='true'], [role='dialog']")) {
    return false;
  }
  const active = document.activeElement;
  if (active && active !== document.body) {
    if (active.closest(POPUPS)) {
      return false;
    }
    if (active.matches(FIELDS) && !active.hasAttribute("data-composer-input")) {
      return false;
    }
  }
  return true;
}

/**
 * While `enabled` (this conversation has a live turn), Escape calls `onStop`.
 * It never clears or retracts anything.
 */
export default function useStopOnEscape(enabled, onStop) {
  const stopRef = useRef(onStop);
  useEffect(() => {
    stopRef.current = onStop;
  });

  useEffect(() => {
    if (!enabled) {
      return undefined;
    }
    const onKeyDown = (event) => {
      if (event.key !== "Escape" || !escapeIsFree(event)) {
        return;
      }
      event.preventDefault();
      stopRef.current?.();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [enabled]);
}
