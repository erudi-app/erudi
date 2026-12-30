import React from "react";
import PropTypes from "prop-types";

// What a read-out shows while its value is not known yet, or while the panels
// of the Arena have different ones.
export const NO_VALUE = "\u2013";

/**
 * The dash beside a control whose value the panels of the Arena do not share
 * (undefined). The control itself says it to a screen reader.
 */
export default function DiffersMark({ value }) {
  if (value !== undefined) return null;
  return (
    <span
      aria-hidden
      className="text-[11px] font-semibold text-emerald-200/90 bg-emerald-500/10 px-2 py-0.5 rounded-md border border-emerald-400/25"
    >
      {NO_VALUE}
    </span>
  );
}

DiffersMark.propTypes = { value: PropTypes.any };
