import React, { useLayoutEffect, useRef } from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import { Trash2 } from "lucide-react";
import ModalShell from "./ModalShell";

/**
 * A confirmation in the command popups' shell (#585): a title, what
 * confirming does, and Cancel / confirm. Cancel comes first and takes the
 * focus, so Enter right away backs out; Escape, the close button and a click
 * outside back out too. It confirms once per opening: a second click, while
 * the dialog plays its closing animation (still on screen, still clickable),
 * does nothing. `danger` paints the confirm button as the deletion it is.
 */
export default function ConfirmDialog({
  isOpen,
  title,
  message,
  confirmLabel,
  onConfirm,
  onClose,
  testId,
  danger = false,
}) {
  const { t } = useTranslation();
  // A ref, not state: the closing dialog keeps the handlers of its last
  // render, and only a ref is read fresh by them.
  const confirmedRef = useRef(false);
  const openRef = useRef(isOpen);
  // A layout effect: a click may come as soon as the dialog is on screen.
  useLayoutEffect(() => {
    openRef.current = isOpen;
    if (isOpen) confirmedRef.current = false;
  }, [isOpen]);

  const confirm = () => {
    if (!openRef.current || confirmedRef.current) return;
    confirmedRef.current = true;
    onConfirm();
  };

  return (
    <ModalShell isOpen={isOpen} onClose={onClose} title={title} subtitle={message}>
      <div className="flex justify-end gap-2">
        <button
          type="button"
          data-testid={testId ? `${testId}-cancel` : undefined}
          onClick={onClose}
          className="rounded-xl px-4 py-2 text-sm font-semibold bg-white/5 hover:bg-white/10 border border-white/10 hover:border-white/20 text-gray-100 transition"
        >
          {t("common:actions.cancel")}
        </button>
        <button
          type="button"
          data-testid={testId ? `${testId}-confirm` : undefined}
          onClick={confirm}
          className={`flex items-center gap-2 rounded-xl px-4 py-2 text-sm font-semibold border text-white transition ${
            danger
              ? "bg-red-500 hover:bg-red-600 border-white/20"
              : "bg-emerald-500/80 hover:bg-emerald-500 border-emerald-400/40"
          }`}
        >
          {danger && <Trash2 aria-hidden className="w-4 h-4" />}
          {confirmLabel}
        </button>
      </div>
    </ModalShell>
  );
}

ConfirmDialog.propTypes = {
  isOpen: PropTypes.bool.isRequired,
  title: PropTypes.string.isRequired,
  message: PropTypes.string.isRequired,
  confirmLabel: PropTypes.string.isRequired,
  onConfirm: PropTypes.func.isRequired,
  onClose: PropTypes.func.isRequired,
  // Names the buttons for the end-to-end suite: `<testId>-cancel`, `<testId>-confirm`.
  testId: PropTypes.string,
  // The confirmation destroys something: red button, as a model's deletion.
  danger: PropTypes.bool,
};
