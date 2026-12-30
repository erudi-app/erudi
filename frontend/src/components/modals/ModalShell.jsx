import React, { useId, useRef } from "react";
import PropTypes from "prop-types";
import { motion, AnimatePresence } from "framer-motion";
import { X } from "lucide-react";
import { useTranslation } from "react-i18next";
import useDialogKeyboard from "./useDialogKeyboard";

// The first field, never the close button nor a `?` help button (its tooltip
// would open over the field it explains), and outside a part the popup marks to
// be passed over (the settings window's Model section); the first field of that
// part when nothing else can take it.
function initialFocus(fields) {
  const own = fields.filter(
    (el) => !el.hasAttribute("data-dialog-close") && !el.hasAttribute("data-help-tip")
  );
  return own.find((el) => !el.closest("[data-initial-focus-skip]")) ?? own[0] ?? fields[0];
}

/**
 * The shell the command popups share (#585), in the app's glass modal style.
 * When it opens it takes the focus (its first field, outside any part marked
 * `data-initial-focus-skip`), keeps Tab and
 * Shift+Tab inside, closes on Escape, and gives the focus back to the element
 * that held it before. A popup never opens another one on top of itself.
 *
 * The panel is at most 85 % of the window's height: the title and the close
 * button stay in place and the body (`children`, `data-testid="modal-body"`)
 * scrolls inside it, so a window of many sections stays usable on a small
 * screen.
 */
export default function ModalShell({
  isOpen,
  onClose,
  title,
  subtitle,
  children,
  width = "max-w-lg",
}) {
  const { t } = useTranslation();
  const titleId = useId();
  const subtitleId = useId();
  const panelRef = useRef(null);

  useDialogKeyboard(panelRef, { isOpen, onClose, initialFocus });

  return (
    <AnimatePresence>
      {isOpen && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.2 }}
          className="fixed inset-0 bg-black/60 backdrop-blur-sm flex items-center justify-center z-[9999] p-4"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) onClose();
          }}
        >
          <motion.div
            ref={panelRef}
            role="dialog"
            aria-modal
            aria-labelledby={titleId}
            aria-describedby={subtitle ? subtitleId : undefined}
            // A click on a spot with no field focuses the panel, so the keys
            // stay inside the popup.
            tabIndex={-1}
            initial={{ opacity: 0, scale: 0.95, y: 20 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.95, y: 20 }}
            transition={{ duration: 0.3, ease: [0.16, 1, 0.3, 1] }}
            className={`relative w-full outline-none ${width}`}
          >
            <div
              className={[
                "relative flex w-full max-h-[85vh] flex-col rounded-[26px]",
                "border border-white/10",
                "bg-[rgba(22,40,36,0.85)] backdrop-blur-[18px] saturate-[1.4]",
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
              <div className="relative z-10 flex min-h-0 flex-col">
                <div className="flex shrink-0 items-start justify-between gap-4 px-6 pt-6 pb-5">
                  <div className="min-w-0">
                    <h2
                      id={titleId}
                      className="text-xl font-semibold tracking-tight text-[#F2F7F4]"
                    >
                      {title}
                    </h2>
                    {subtitle && (
                      <p id={subtitleId} className="mt-1 text-sm text-gray-300/80">
                        {subtitle}
                      </p>
                    )}
                  </div>
                  <button
                    data-dialog-close=""
                    type="button"
                    onClick={onClose}
                    aria-label={t("common:actions.close")}
                    className="inline-flex shrink-0 items-center justify-center w-8 h-8 rounded-lg bg-white/5 hover:bg-white/10 border border-white/10 hover:border-white/20 text-gray-300 hover:text-gray-100 transition"
                  >
                    <X className="w-4 h-4" aria-hidden />
                  </button>
                </div>
                <div
                  data-testid="modal-body"
                  className="min-h-0 flex-1 overflow-y-auto custom-scroll px-6 pb-6"
                >
                  {children}
                </div>
              </div>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

ModalShell.propTypes = {
  isOpen: PropTypes.bool.isRequired,
  onClose: PropTypes.func.isRequired,
  title: PropTypes.string.isRequired,
  subtitle: PropTypes.string,
  children: PropTypes.node,
  width: PropTypes.string,
};
