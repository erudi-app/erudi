import React from "react";
import PropTypes from "prop-types";

/**
 * Accessible on/off switch (role="switch") in the app's emerald pill style.
 * Shared by the Settings page and the conversation settings panels so the
 * control looks identical everywhere. `differs`: the panels of the Arena do not
 * share the value; the thumb stands in the middle, a click turns it on, and it
 * reads as a mixed checkbox, a state a switch does not have.
 */
export default function ToggleSwitch({
  checked,
  onChange,
  label,
  disabled = false,
  differs = false,
}) {
  const track = checked ? "bg-emerald-600 hover:bg-emerald-700" : "bg-white/20 hover:bg-white/30";
  const place = checked ? "translate-x-6" : differs ? "translate-x-3.5" : "translate-x-1";
  return (
    <button
      type="button"
      role={differs ? "checkbox" : "switch"}
      aria-checked={differs ? "mixed" : checked}
      aria-label={label}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className={`relative inline-flex h-6 w-11 shrink-0 items-center rounded-full transition-colors ${track} ${
        disabled ? "opacity-50 cursor-not-allowed" : "cursor-pointer"
      }`}
    >
      <span
        className={`inline-block h-4 w-4 transform rounded-full transition-transform ${
          differs ? "bg-white/50" : "bg-white"
        } ${place}`}
      />
    </button>
  );
}

ToggleSwitch.propTypes = {
  checked: PropTypes.bool.isRequired,
  onChange: PropTypes.func.isRequired,
  label: PropTypes.string.isRequired,
  disabled: PropTypes.bool,
  differs: PropTypes.bool,
};
