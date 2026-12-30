import React from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import RangeSlider from "./RangeSlider";
import { REASONING_EFFORT_LEVELS } from "../utils/reasoningEffort";

/**
 * The reasoning effort as a 5-notch graduated slider (#609): positions 0-4
 * are the levels none, low, medium, high, xhigh, each notch labelled. A null
 * value (not known yet) renders the slider disabled, an undefined one (the
 * panels of the Arena have different levels) with no level (`RangeSlider`).
 */
export default function EffortSlider({ value, onChange, disabled = false, label }) {
  const { t } = useTranslation();
  const known = value !== null && value !== undefined;
  const index = known ? Math.max(0, REASONING_EFFORT_LEVELS.indexOf(value)) : value;
  const levelLabel = (level) => t(`chat:config.effort.levels.${level}`);

  return (
    <div className="w-full">
      <RangeSlider
        value={index}
        max={REASONING_EFFORT_LEVELS.length - 1}
        step={1}
        label={label}
        valueText={known ? levelLabel(value) : undefined}
        onChange={(position) => onChange(REASONING_EFFORT_LEVELS[position])}
        disabled={disabled}
      />
      <div className="mt-1.5 flex justify-between text-[11px] text-gray-400" aria-hidden>
        {REASONING_EFFORT_LEVELS.map((level, i) => (
          <span key={level} className={i === index ? "font-semibold text-emerald-300" : ""}>
            {levelLabel(level)}
          </span>
        ))}
      </div>
    </div>
  );
}

EffortSlider.propTypes = {
  value: PropTypes.oneOf(REASONING_EFFORT_LEVELS),
  onChange: PropTypes.func.isRequired,
  disabled: PropTypes.bool,
  label: PropTypes.string.isRequired,
};
