import React, { useId, useRef } from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import { FileText } from "lucide-react";

// A pointer that moved farther than this between press and release was
// selecting text or dragging, not clicking.
const DRAG_TOLERANCE_PX = 4;

/**
 * A message waiting its turn in the conversation (1.4.0), below the answer
 * being written: dimmed, labelled "Queued", and brought back into the
 * composer to be edited by a click on it or Enter / Space. Only the bubble
 * reacts, never the width of its row; its own text names it for a screen
 * reader (the hint describes it), and its text can still be selected. Without
 * `onPullBack` it only waits: a prompt of the Arena another panel is already
 * answering.
 */
export default function QueuedMessage({
  text,
  images,
  attachmentNames,
  bubbleClassName,
  onPullBack = null,
  queueId,
}) {
  const { t } = useTranslation();
  const hintId = useId();
  const pressedAt = useRef(null);

  const handleClick = (e) => {
    const start = pressedAt.current;
    pressedAt.current = null;
    if (start && Math.hypot(e.clientX - start.x, e.clientY - start.y) > DRAG_TOLERANCE_PX) {
      return;
    }
    if (window.getSelection?.()?.toString().trim()) {
      return;
    }
    onPullBack();
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      onPullBack();
    }
  };

  // The bubble is a button only when a click brings the message back.
  const pullBackProps = onPullBack
    ? {
        role: "button",
        tabIndex: 0,
        "aria-describedby": hintId,
        title: t("chat:queue.pullBackHint"),
        onMouseDown: (e) => {
          pressedAt.current = { x: e.clientX, y: e.clientY };
        },
        onClick: handleClick,
        onKeyDown: handleKeyDown,
      }
    : {};

  return (
    <div
      data-testid="queued-message"
      data-queue-id={queueId}
      className="flex flex-col items-end mb-2"
    >
      <div
        {...pullBackProps}
        className={[
          "flex w-fit max-w-[75%] flex-col items-end gap-2 rounded-2xl opacity-60",
          onPullBack
            ? "cursor-pointer transition-opacity hover:opacity-80 focus-visible:opacity-80 focus-visible:outline focus-visible:outline-2 focus-visible:outline-emerald-400/60"
            : "",
        ].join(" ")}
      >
        {images.length > 0 && (
          <div className="flex flex-wrap justify-end gap-2 rounded-2xl border border-white/10 p-2">
            {images.map((src, i) => (
              <img
                key={i}
                src={src}
                alt={t("chat:message.attachmentAlt", { index: i + 1 })}
                className="max-h-32 max-w-full rounded-xl border border-white/10"
              />
            ))}
          </div>
        )}
        {attachmentNames.length > 0 && (
          <div className="flex flex-wrap justify-end gap-2">
            {attachmentNames.map((name, i) => (
              <span
                key={`${name}-${i}`}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--line)] px-2 py-0.5 text-xs text-[var(--ink-faint)]"
              >
                <FileText className="h-3.5 w-3.5 shrink-0" aria-hidden />
                <span className="truncate max-w-[16rem]">{name}</span>
              </span>
            ))}
          </div>
        )}
        {text && (
          <div className={`break-words w-fit p-4 rounded-2xl ${bubbleClassName}`}>
            <pre className="whitespace-pre-wrap font-sans">{text}</pre>
          </div>
        )}
      </div>
      <div id={hintId} className="px-1 pt-1 text-xs italic text-[var(--ink-faint)]">
        {t("chat:queue.label")}
        {onPullBack && <span className="sr-only">. {t("chat:queue.pullBackHint")}</span>}
      </div>
    </div>
  );
}

QueuedMessage.propTypes = {
  // The message's readable text ("" for images or documents alone).
  text: PropTypes.string.isRequired,
  images: PropTypes.arrayOf(PropTypes.string).isRequired,
  attachmentNames: PropTypes.arrayOf(PropTypes.string).isRequired,
  // The user bubble's look, from the page.
  bubbleClassName: PropTypes.string.isRequired,
  onPullBack: PropTypes.func,
  // The name of its mirror row in the backend's queue (the turn store's
  // `queueId`), for the end-to-end suite's wait on it.
  queueId: PropTypes.string,
};
