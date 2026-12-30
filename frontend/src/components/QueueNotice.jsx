import React, { useEffect, useState } from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";

// How long the notice stays, from the moment it was said, and how long its
// fade lasts at the end of it.
export const QUEUE_NOTICE_MS = 4000;
const FADE_MS = 500;

// The sentence of each word the turn store says about a conversation's queue.
const NOTICE_KEYS = {
  queuedHere: "chat:queue.notice.queuedHere",
  queuedBehind: "chat:queue.notice.queuedBehind",
  queuedBehindArena: "chat:queue.notice.queuedBehindArena",
  gone: "chat:queue.notice.gone",
  arenaQueuedHere: "arena:queue.queuedHere",
  arenaQueuedBehind: "arena:queue.queuedBehind",
};

/**
 * The discreet line near the composer about a message that did not start at
 * once (1.4.0): queued behind this conversation's answer, waiting behind
 * another conversation or behind the Arena, or a queued message that was
 * already sent; in the Arena, a prompt queued behind its answers or behind a
 * conversation. It goes on its own about four seconds after it was said, so
 * coming back to the conversation later shows nothing stale. The
 * `CommandNotice` vocabulary, without a close button.
 */
export default function QueueNotice({ notice }) {
  const { t } = useTranslation();
  const seq = notice?.seq ?? null;
  const at = notice?.at ?? 0;
  // When this notice line appeared: a notice said long enough before it
  // (the page comes back to the conversation) is not shown at all.
  const [mountedAt] = useState(() => Date.now());
  // The notices that have faded and gone, by number.
  const [fadingSeq, setFadingSeq] = useState(null);
  const [goneSeq, setGoneSeq] = useState(null);

  useEffect(() => {
    if (seq === null) return undefined;
    const remaining = QUEUE_NOTICE_MS - (Date.now() - at);
    const fade = setTimeout(() => setFadingSeq(seq), Math.max(0, remaining - FADE_MS));
    const gone = setTimeout(() => setGoneSeq(seq), Math.max(0, remaining));
    return () => {
      clearTimeout(fade);
      clearTimeout(gone);
    };
  }, [seq, at]);

  const key = notice ? NOTICE_KEYS[notice.kind] : null;
  if (!key || goneSeq === seq || mountedAt - at >= QUEUE_NOTICE_MS) {
    return null;
  }
  return (
    <div
      role="status"
      aria-live="polite"
      data-testid="queue-notice"
      data-kind={notice.kind}
      className={[
        "mb-2 w-fit px-3 py-1.5 rounded-lg border text-xs",
        "bg-white/5 border-white/15 text-gray-200",
        "transition-opacity duration-500",
        fadingSeq === seq ? "opacity-0" : "opacity-100",
      ].join(" ")}
    >
      {t(key)}
    </div>
  );
}

QueueNotice.propTypes = {
  // The turn store's `queueNotice`: { kind, at (ms), seq }, or null.
  notice: PropTypes.shape({
    kind: PropTypes.oneOf(Object.keys(NOTICE_KEYS)).isRequired,
    at: PropTypes.number.isRequired,
    seq: PropTypes.number.isRequired,
  }),
};
