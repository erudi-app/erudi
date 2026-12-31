import { useEffect, useRef } from "react";

const FOCUSABLE = [
  "a[href]",
  "button:not([disabled])",
  "input:not([disabled])",
  "select:not([disabled])",
  "textarea:not([disabled])",
  '[tabindex]:not([tabindex="-1"])',
].join(",");

const fieldsOf = (panel) => Array.from(panel?.querySelectorAll(FOCUSABLE) ?? []);

/**
 * The keyboard of a dialog, whose panel is `panelRef`. When it opens, the focus
 * goes to `initialFocus(fields)` (its focusable elements, in order), and again
 * when `focusKey` changes: the dialog asks something else. Tab and Shift+Tab
 * stay inside, Escape closes, and closing gives the focus back to the element
 * that held it before.
 */
export default function useDialogKeyboard(
  panelRef,
  { isOpen, onClose, initialFocus, focusKey = null }
) {
  const latest = useRef({ onClose, initialFocus });
  useEffect(() => {
    latest.current = { onClose, initialFocus };
  });

  useEffect(() => {
    if (!isOpen) return undefined;
    const previous = document.activeElement;
    return () => {
      // The element that opened the dialog may be gone (a re-rendered list).
      if (previous?.isConnected) previous.focus();
    };
  }, [isOpen]);

  // After the effect above, which must see who held the focus first.
  useEffect(() => {
    if (isOpen) latest.current.initialFocus(fieldsOf(panelRef.current))?.focus();
  }, [isOpen, focusKey, panelRef]);

  // The keys are heard on the document while the dialog is open: a click on a
  // heading, a label or the padding leaves the focus on the panel or on the
  // page body, and Escape and the Tab trap must still work from there.
  useEffect(() => {
    if (!isOpen) return undefined;
    const handleKeyDown = (e) => {
      // An input method composing (Chinese, Japanese): its Escape cancels the
      // composition, never the dialog.
      if (e.defaultPrevented || e.isComposing || e.keyCode === 229) return;
      if (e.key === "Escape") {
        e.preventDefault();
        latest.current.onClose();
        return;
      }
      if (e.key !== "Tab") return;
      const panel = panelRef.current;
      const fields = fieldsOf(panel);
      if (fields.length === 0) return;
      const first = fields[0];
      const last = fields[fields.length - 1];
      const active = document.activeElement;
      // Focus on the panel itself (after a click) counts as outside its fields.
      const inside = panel.contains(active) && active !== panel;
      if (e.shiftKey && (active === first || !inside)) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && (active === last || !inside)) {
        e.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [isOpen, panelRef]);
}
