import React, { useRef } from "react";
import PropTypes from "prop-types";
import { motion, AnimatePresence } from "framer-motion";
import useDialogKeyboard from "./useDialogKeyboard";

export const PRIMARY = "bg-emerald-500 hover:bg-emerald-600 text-[#0f2f25] shadow";
export const SECONDARY = "bg-white/10 hover:bg-white/15 text-gray-100 backdrop-blur-sm shadow-sm";
export const BUTTON =
  "rounded-full px-5 py-2 text-sm font-semibold border border-white/20 transition active:scale-95 focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60 focus-visible:ring-offset-2 focus-visible:ring-offset-[#0c1614]";

const initialFocus = (fields) => fields.find((el) => el.hasAttribute("data-initial-focus"));

/**
 * The glass panel of the questions about a model (its download, its update),
 * over the blurred page, with the look of their buttons. The keyboard stays in
 * it (`useDialogKeyboard`): the element marked `data-initial-focus` has the
 * focus when it opens, and again when `focusKey` changes.
 *
 * The content brings its own title and what a screen reader says with it, whose
 * ids are `titleId` and `describedBy`.
 */
export default function DialogPanel({
  isOpen,
  onClose,
  titleId,
  describedBy,
  focusKey,
  variant,
  testId,
  children,
}) {
  const panelRef = useRef(null);
  useDialogKeyboard(panelRef, { isOpen, onClose, initialFocus, focusKey });
  return (
    <AnimatePresence>
      {isOpen && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.2 }}
          ref={panelRef}
          role="dialog"
          aria-modal={true}
          aria-labelledby={titleId}
          aria-describedby={describedBy}
          data-testid={testId}
          data-variant={variant}
          className="fixed inset-0 bg-black/60 backdrop-blur-sm flex items-center justify-center z-[9999] p-4"
        >
          <motion.div
            initial={{ opacity: 0, scale: 0.95, y: 20 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.95, y: 20 }}
            transition={{ duration: 0.3, ease: [0.16, 1, 0.3, 1] }}
            className="relative w-full max-w-md"
          >
            <div
              className={[
                "relative w-full rounded-[26px] overflow-hidden",
                "border border-white/10",
                "bg-[rgba(22,40,36,0.45)] backdrop-blur-[18px] saturate-[1.4]",
                "shadow-[0_8px_30px_-4px_rgba(0,0,0,0.45),0_2px_6px_-1px_rgba(0,0,0,0.4),inset_0_1px_0_rgba(255,255,255,0.06)]",
              ].join(" ")}
            >
              <div
                aria-hidden
                className="absolute inset-0 pointer-events-none rounded-[26px] mix-blend-overlay"
                style={{
                  background:
                    "linear-gradient(to bottom, rgba(255,255,255,0.18), rgba(255,255,255,0) 40%)",
                }}
              />
              <div className="relative z-10 p-6">{children}</div>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

DialogPanel.propTypes = {
  isOpen: PropTypes.bool.isRequired,
  onClose: PropTypes.func.isRequired,
  titleId: PropTypes.string.isRequired,
  describedBy: PropTypes.string.isRequired,
  // Any value that changes when the dialog asks something else.
  focusKey: PropTypes.any,
  variant: PropTypes.string,
  testId: PropTypes.string,
  children: PropTypes.node,
};
