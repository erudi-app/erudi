import { useEffect, useRef } from "react";

/**
 * Escape closes an open overlay, the way every dialog is expected to: the key
 * is marked handled (`preventDefault`), so the page behind it (the Stop
 * gesture of a conversation, for one) never also acts on it. The listener only
 * exists while the overlay is open.
 */
export default function useCloseOnEscape(isOpen, onClose) {
  const closeRef = useRef(onClose);
  useEffect(() => {
    closeRef.current = onClose;
  });

  useEffect(() => {
    if (!isOpen) return undefined;
    const onKeyDown = (event) => {
      if (event.key !== "Escape" || event.defaultPrevented) return;
      event.preventDefault();
      closeRef.current?.();
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [isOpen]);
}
