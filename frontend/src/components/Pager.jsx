import React from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { formatNumber } from "../i18n/format";

const BUTTON =
  "inline-flex items-center justify-center w-6 h-6 rounded-md transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60";

/**
 * "‹ 1 / 3 ›" beside the title of a paged list. `page` starts at 0; `label`
 * names the list for a screen reader. An end's arrow stays focusable
 * (`aria-disabled`), so the focus is never lost on the last page. Nothing at
 * all for a single page.
 */
export default function Pager({ page, count, onChange, label }) {
  const { t } = useTranslation();
  if (count <= 1) return null;

  const arrow = (direction) => {
    const { Icon, target, name } = direction;
    const off = target < 0 || target >= count;
    return (
      <button
        type="button"
        data-testid={direction.testId}
        aria-label={name}
        aria-disabled={off}
        onClick={() => !off && onChange(target)}
        className={`${BUTTON} ${
          off
            ? "text-[var(--ink-faint)] opacity-50 cursor-default"
            : "text-[var(--ink-dim)] hover:text-[var(--ink)]"
        }`}
      >
        <Icon aria-hidden className="w-4 h-4" />
      </button>
    );
  };

  const previous = {
    Icon: ChevronLeft,
    target: page - 1,
    name: t("models:pager.previous"),
    testId: "pager-previous",
  };
  const next = {
    Icon: ChevronRight,
    target: page + 1,
    name: t("models:pager.next"),
    testId: "pager-next",
  };

  return (
    <div role="group" aria-label={label} className="flex shrink-0 items-center gap-1.5">
      {arrow(previous)}
      <span role="status" className="mono text-xs text-[var(--ink-dim)]">
        {t("models:pager.position", {
          page: formatNumber(page + 1),
          count: formatNumber(count),
        })}
      </span>
      {arrow(next)}
    </div>
  );
}

Pager.propTypes = {
  page: PropTypes.number.isRequired,
  count: PropTypes.number.isRequired,
  onChange: PropTypes.func.isRequired,
  label: PropTypes.string.isRequired,
};
