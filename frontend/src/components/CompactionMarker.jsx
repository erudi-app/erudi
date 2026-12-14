import React, { useId, useState } from "react";
import PropTypes from "prop-types";
import { ChevronDown, ChevronRight } from "lucide-react";
import { useTranslation } from "react-i18next";

// Where a compaction took over (#614).
//
// One discreet separator per compaction the turn ran (the `done` events of its
// trace), stacked in order above the turn's reasoning strip and answer: a thin
// rule with how many earlier messages were summarized and why -- the
// conversation outgrew the model's context (`length`) or this computer's
// memory bounds it (`memory`). The summary is readable on demand, as plain
// text (never markdown: it is the model's working memory, shown as written).
// A lost summary says the earlier messages were dropped, and offers the
// previous summary the model still keeps, when there is one.
//
// A /compact run (#585, `manual: true`) is drawn the same way BELOW the answer
// it was saved on, with its own copy ("You summarized N earlier messages.")
// whatever its reason. The conversation's last automatic compaction is drawn
// above the first message it kept when that message is on screen (1.5.0,
// `keptFromSeparator` in utils/messageGestures.js): the page passes it here
// with that message's row.

const REASON_KEYS = {
  length: { counted: "chat:compaction.length", uncounted: "chat:compaction.lengthNoCount" },
  memory: { counted: "chat:compaction.memory", uncounted: "chat:compaction.memoryNoCount" },
};

const MANUAL_KEYS = {
  counted: "chat:compaction.manual",
  uncounted: "chat:compaction.manualNoCount",
};

function reasonKeys(reason) {
  return Object.prototype.hasOwnProperty.call(REASON_KEYS, reason)
    ? REASON_KEYS[reason]
    : REASON_KEYS.length;
}

function CompactionSeparator({ event }) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  // Unique per separator, so each toggle names its own panel.
  const panelId = useId();
  const count = Number.isInteger(event.summarized) && event.summarized > 0 ? event.summarized : 0;
  const keys = event.manual === true ? MANUAL_KEYS : reasonKeys(event.reason);
  const lost = event.summary_lost === true;
  let label;
  if (lost) {
    label = t("chat:compaction.lost");
  } else if (count > 0) {
    label = t(keys.counted, { count });
  } else {
    label = t(keys.uncounted);
  }
  const summary = typeof event.summary === "string" ? event.summary.trim() : "";
  const showLabel = lost ? t("chat:compaction.showKeptSummary") : t("chat:compaction.showSummary");

  return (
    <div
      data-testid="compaction-separator"
      data-manual={event.manual === true}
      className="flex flex-col gap-1 text-xs text-[var(--ink-faint)]"
    >
      <div className="flex items-center gap-3">
        <span aria-hidden="true" className="h-px flex-1 bg-[var(--line)]" />
        <span className="text-center">{label}</span>
        <span aria-hidden="true" className="h-px flex-1 bg-[var(--line)]" />
      </div>
      {summary && (
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          aria-expanded={open}
          aria-controls={panelId}
          className="mx-auto flex items-center gap-1 transition-colors hover:text-[var(--ink)]"
        >
          {open ? (
            <ChevronDown className="h-3.5 w-3.5 shrink-0" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 shrink-0" />
          )}
          <span>{open ? t("chat:compaction.hideSummary") : showLabel}</span>
        </button>
      )}
      {summary && open && (
        <div
          id={panelId}
          className="mx-auto max-h-48 max-w-[75%] overflow-y-auto whitespace-pre-wrap rounded-xl border border-[var(--line-strong)] bg-white/[0.03] px-3 py-2 leading-relaxed text-[var(--ink-dim)]"
        >
          {summary}
        </div>
      )}
    </div>
  );
}

CompactionSeparator.propTypes = {
  event: PropTypes.shape({
    summarized: PropTypes.number,
    reason: PropTypes.string,
    summary: PropTypes.string,
    summary_lost: PropTypes.bool,
    manual: PropTypes.bool,
  }).isRequired,
};

export default function CompactionMarker({ events, below = false }) {
  if (!Array.isArray(events) || events.length === 0) {
    return null;
  }
  // Keyed by the event's index within the message: each separator keeps its
  // own open/closed state while the turn's trace grows.
  return (
    <div className={`${below ? "mt-2" : "mb-2"} flex flex-col gap-2 self-stretch`}>
      {events.map((event, i) => (
        <CompactionSeparator key={i} event={event} />
      ))}
    </div>
  );
}

CompactionMarker.propTypes = {
  // The turn's {"t":"compaction","phase":"done",...} events, in order.
  events: PropTypes.arrayOf(PropTypes.object),
  // The separators sit below the answer (the /compact runs saved on it)
  // rather than above it (the compactions its turn ran).
  below: PropTypes.bool,
};
