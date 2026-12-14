import React, { useEffect, useRef, useState } from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import { FileText, X } from "lucide-react";
import { baseName } from "../utils/messageContent";

/**
 * The inline composer of "Edit this message" (1.5.0), in place of the
 * message's bubble: its text, its images and its documents, prefilled from
 * the message's record. The text is edited, an image or a document can be
 * removed; Send hands the content to the page (which asks the confirmation
 * when other messages follow), Cancel or Escape leaves the message as it was.
 * Enter sends and Shift+Enter breaks the line, as in the composer.
 */
export default function InlineMessageEditor({ initial, onSend, onCancel, sendDisabled = false }) {
  const { t } = useTranslation();
  const [text, setText] = useState(initial.question);
  const [images, setImages] = useState(() =>
    initial.images.map((dataUrl, i) => ({ dataUrl, path: initial.imagePaths[i] ?? "" }))
  );
  const [attachments, setAttachments] = useState(initial.attachments);
  const inputRef = useRef(null);

  useEffect(() => {
    const input = inputRef.current;
    if (!input) return;
    input.focus();
    // The caret at the end of the text, where an edit usually goes on.
    input.setSelectionRange(input.value.length, input.value.length);
  }, []);

  const empty = text.trim() === "" && images.length === 0 && attachments.length === 0;
  const send = () => {
    if (empty || sendDisabled) return;
    onSend({
      question: text,
      images: images.map((image) => image.dataUrl),
      imagePaths: images.map((image) => image.path),
      attachments,
    });
  };

  const handleKeyDown = (e) => {
    // An input method composing (Chinese, Japanese) owns Enter and Escape.
    if (e.nativeEvent?.isComposing || e.keyCode === 229) return;
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    } else if (e.key === "Escape") {
      // Handled here: the page's Escape (Stop) never sees it.
      e.preventDefault();
      e.stopPropagation();
      onCancel();
    }
  };

  return (
    <div
      data-testid="message-editor"
      className="ml-auto flex w-full max-w-[75%] flex-col gap-2 rounded-2xl rounded-tr-none border border-white/15 bg-[#191919] p-3 text-white transition-colors focus-within:border-emerald-400/60"
    >
      {images.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {images.map((image, i) => (
            <div key={`${image.path}-${i}`} className="relative">
              <img
                src={image.dataUrl}
                alt={t("chat:message.attachmentAlt", { index: i + 1 })}
                className="max-h-24 max-w-[10rem] rounded-xl border border-white/10"
              />
              <button
                type="button"
                onClick={() => setImages((prev) => prev.filter((_, j) => j !== i))}
                aria-label={t("chat:editor.removeImage", { index: i + 1 })}
                title={t("chat:editor.removeImage", { index: i + 1 })}
                className="absolute -right-2 -top-2 flex h-5 w-5 items-center justify-center rounded-full border border-white/20 bg-[#272727] text-gray-300 transition-colors hover:text-white"
              >
                <X size={12} aria-hidden />
              </button>
            </div>
          ))}
        </div>
      )}
      {attachments.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {attachments.map((path, i) => {
            const name = baseName(path);
            return (
              <span
                key={`${path}-${i}`}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--line)] px-2 py-0.5 text-xs text-[var(--ink-faint)]"
              >
                <FileText className="h-3.5 w-3.5 shrink-0" aria-hidden />
                <span className="max-w-[16rem] truncate">{name}</span>
                <button
                  type="button"
                  onClick={() => setAttachments((prev) => prev.filter((_, j) => j !== i))}
                  aria-label={t("chat:editor.removeDocument", { name })}
                  title={t("chat:editor.removeDocument", { name })}
                  className="text-gray-400 transition-colors hover:text-white"
                >
                  <X size={12} aria-hidden />
                </button>
              </span>
            );
          })}
        </div>
      )}
      <textarea
        ref={inputRef}
        data-testid="message-editor-input"
        aria-label={t("chat:editor.label")}
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={handleKeyDown}
        rows={Math.min(10, Math.max(2, text.split("\n").length))}
        // The forms plugin styles every textarea (a border, a blue ring on
        // focus): the box carries the app's green focus cue instead.
        className="w-full resize-none border-0 bg-transparent p-0 font-sans text-white placeholder:text-gray-500 focus:shadow-none focus:outline-none focus:ring-0"
      />
      <div className="flex justify-end gap-2">
        <button
          type="button"
          data-testid="message-editor-cancel"
          onClick={onCancel}
          className="rounded-xl border border-white/10 bg-white/5 px-3 py-1.5 text-xs font-semibold text-gray-100 transition hover:border-white/20 hover:bg-white/10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60"
        >
          {t("common:actions.cancel")}
        </button>
        <button
          type="button"
          data-testid="message-editor-send"
          onClick={send}
          disabled={empty || sendDisabled}
          className="rounded-xl border border-emerald-400/40 bg-emerald-500/80 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60"
        >
          {t("chat:editor.send")}
        </button>
      </div>
    </div>
  );
}

InlineMessageEditor.propTypes = {
  // The message as `readMessageRecord` reads it.
  initial: PropTypes.shape({
    question: PropTypes.string.isRequired,
    images: PropTypes.arrayOf(PropTypes.string).isRequired,
    imagePaths: PropTypes.arrayOf(PropTypes.string).isRequired,
    attachments: PropTypes.arrayOf(PropTypes.string).isRequired,
  }).isRequired,
  // ({question, images, imagePaths, attachments}) => void
  onSend: PropTypes.func.isRequired,
  onCancel: PropTypes.func.isRequired,
  // The conversation is busy meanwhile (an answer, a queued message).
  sendDisabled: PropTypes.bool,
};
