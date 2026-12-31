import React from "react";
import PropTypes from "prop-types";

// The colour of a pressed segment, by its tone: what the choice means (an
// allowance, a question, a refusal, a choice that removes every question).
const PRESSED = {
  neutral: "bg-white/10 text-[var(--ink)]",
  good: "bg-emerald-500/20 text-emerald-100",
  ask: "bg-amber-400/15 text-amber-100",
  danger: "bg-red-500/15 text-red-200",
};
// A segment not pressed keeps a hint of its tone where the tone is a warning.
const RESTING = {
  neutral: "text-[var(--ink-dim)] hover:text-[var(--ink)]",
  good: "text-[var(--ink-dim)] hover:text-[var(--ink)]",
  ask: "text-[var(--ink-dim)] hover:text-[var(--ink)]",
  danger: "text-red-300/80 hover:text-red-200",
};

/**
 * A row of mutually exclusive buttons, one pressed (`aria-pressed`): the
 * permission modes and the rule decisions. Each option is `{value, label,
 * testId, tone}`; picking the pressed one again does nothing.
 */
export default function SegmentedControl({
  options,
  value,
  onChange,
  label,
  disabled = false,
  size = "md",
}) {
  const pad = size === "sm" ? "px-2.5 py-1 text-[12px]" : "px-3.5 py-1.5 text-[13px]";
  return (
    <div
      role="group"
      aria-label={label}
      className="inline-flex shrink-0 items-center gap-0.5 rounded-xl border border-[var(--line-strong)] bg-[var(--canvas)] p-0.5"
    >
      {options.map((option) => {
        const pressed = option.value === value;
        const colours = pressed
          ? (PRESSED[option.tone] ?? PRESSED.neutral)
          : (RESTING[option.tone] ?? RESTING.neutral);
        return (
          <button
            key={option.value}
            type="button"
            data-testid={option.testId}
            aria-pressed={pressed}
            disabled={disabled}
            onClick={() => {
              if (!pressed) onChange(option.value);
            }}
            className={`rounded-lg ${pad} whitespace-nowrap transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60 disabled:cursor-not-allowed disabled:opacity-50 ${colours}`}
          >
            {option.label}
          </button>
        );
      })}
    </div>
  );
}

SegmentedControl.propTypes = {
  options: PropTypes.arrayOf(
    PropTypes.shape({
      value: PropTypes.string.isRequired,
      label: PropTypes.string.isRequired,
      testId: PropTypes.string,
      tone: PropTypes.oneOf(["neutral", "good", "ask", "danger"]),
    })
  ).isRequired,
  value: PropTypes.string,
  onChange: PropTypes.func.isRequired,
  label: PropTypes.string.isRequired,
  disabled: PropTypes.bool,
  size: PropTypes.oneOf(["sm", "md"]),
};
