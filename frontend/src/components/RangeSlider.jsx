import React from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";

/**
 * The slider of the settings windows: `value` from 0 to `max` by `step`, its
 * filled part painted up to it. Only a move of the slider, by pointer or
 * keyboard, calls `onChange`. A null value (not known yet) disables it.
 *
 * An undefined value is one the panels of the Arena do not share: no thumb, no
 * filled part, and a screen reader hears that the values differ. The slider
 * then rests between two steps, so a move reaches every value, 0 included.
 */
export default function RangeSlider({
  value,
  max,
  step,
  onChange,
  label,
  valueText,
  id,
  disabled = false,
}) {
  const { t } = useTranslation();
  const differs = value === undefined;
  const decimals = step < 1 ? 2 : 0;
  const rest = (Math.floor(max / step / 2) + 0.5) * step;
  const change = (e) => {
    const moved = Number(e.target.value);
    onChange(differs ? Number((Math.round(moved / step) * step).toFixed(decimals)) : moved);
  };
  const pct = differs ? 0 : Math.round(((value ?? 0) / max) * 100);
  return (
    <input
      id={id}
      type="range"
      min="0"
      max={max}
      step={differs ? step / 2 : step}
      aria-label={label}
      aria-valuetext={differs ? t("arena:everyPanel.differ") : valueText}
      value={differs ? rest : (value ?? 0)}
      disabled={disabled || value === null}
      onChange={change}
      className={`erudi-range w-full rounded-full cursor-pointer disabled:cursor-not-allowed disabled:opacity-50 ${
        differs ? "erudi-range-differs" : ""
      }`}
      style={{
        background: `linear-gradient(to right, #25C08A 0%, #1EAB78 ${pct}%, rgba(255,255,255,0.06) ${pct}%, rgba(255,255,255,0.06) 100%)`,
      }}
    />
  );
}

RangeSlider.propTypes = {
  value: PropTypes.number,
  max: PropTypes.number.isRequired,
  step: PropTypes.number.isRequired,
  onChange: PropTypes.func.isRequired,
  label: PropTypes.string.isRequired,
  valueText: PropTypes.string,
  id: PropTypes.string,
  disabled: PropTypes.bool,
};
