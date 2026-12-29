import React, { useEffect, useId, useRef, useState } from "react";
import PropTypes from "prop-types";
import { motion, AnimatePresence } from "framer-motion";
import { ChevronDown, CircleQuestionMark, SlidersHorizontal } from "lucide-react";
import { useTranslation } from "react-i18next";
import Tooltip from "./Tooltip";
import { formatNumber } from "../i18n/format";

// Temperature / top-p read-outs: two decimals in the active locale.
const TWO_DECIMALS = { minimumFractionDigits: 2, maximumFractionDigits: 2 };

function TooltipIcon({ id, side = "right", isXs, isSm }) {
  const { t } = useTranslation();
  const text =
    id === "temperature"
      ? t("chat:header.tooltips.temperature")
      : id === "top-p"
        ? t("chat:header.tooltips.topP")
        : id === "prompt"
          ? t("chat:header.tooltips.prompt")
          : "";
  const widthClass = isXs ? "w-40" : isSm ? "w-52" : "w-64";
  const iconSize = isXs ? "w-3 h-3" : isSm ? "w-3.5 h-3.5" : "w-4 h-4";
  return (
    <Tooltip content={text} side={side} width={widthClass}>
      <CircleQuestionMark
        className={`${iconSize} text-gray-400 hover:text-emerald-400 transition-colors cursor-help`}
      />
    </Tooltip>
  );
}

TooltipIcon.propTypes = {
  id: PropTypes.string.isRequired,
  side: PropTypes.string,
  isXs: PropTypes.bool,
  isSm: PropTypes.bool,
};

// The Arena panel header: a model picker, the creativity and diversity
// sliders, and the panel's custom instructions. A conversation uses
// ConversationHeader and the command popups instead.
export default function HeaderBar({
  initialTemperature = 0.2,
  initialTopP = 0.2,
  onApply,
  // Live callback (#218): every slider edit is pushed to the panel at once,
  // so the displayed value is the value used at send time.
  onLiveChange,
  onCustomizePrompt,
  disabled = false,
  models = [],
  currentModel = "",
  onModelChange,
}) {
  const { t } = useTranslation();
  const [isOpen, setIsOpen] = useState(false);
  const [temperature, setTemperature] = useState(initialTemperature);
  const [topP, setTopP] = useState(initialTopP);

  // Sync internal state with props when they change: adjusted while rendering,
  // so the new value shows without an extra committed render.
  const [seenTemperature, setSeenTemperature] = useState(initialTemperature);
  if (!Object.is(seenTemperature, initialTemperature)) {
    setSeenTemperature(initialTemperature);
    setTemperature(initialTemperature);
  }
  const [seenTopP, setSeenTopP] = useState(initialTopP);
  if (!Object.is(seenTopP, initialTopP)) {
    setSeenTopP(initialTopP);
    setTopP(initialTopP);
  }

  const rootRef = useRef(null);
  const dropdownRef = useRef(null);
  const dropdownTriggerRef = useRef(null);
  const dropdownListId = useId();
  const [isDropdownOpen, setIsDropdownOpen] = useState(false);
  const [tier, setTier] = useState("lg");

  useEffect(() => {
    if (!rootRef.current) {
      return;
    }
    const el = rootRef.current;

    const computeTier = (w) => {
      if (w < 360) {
        return "xs";
      }
      if (w < 520) {
        return "sm";
      }
      if (w < 720) {
        return "md";
      }
      return "lg";
    };

    const ro = new ResizeObserver(([entry]) => {
      const w = entry?.contentRect?.width ?? el.offsetWidth ?? 9999;
      setTier((prev) => {
        const next = computeTier(w);
        return prev === next ? prev : next;
      });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Close dropdown when clicking outside
  useEffect(() => {
    const handleClickOutside = (event) => {
      if (dropdownRef.current && !dropdownRef.current.contains(event.target)) {
        setIsDropdownOpen(false);
      }
    };

    document.addEventListener("mousedown", handleClickOutside);
    return () => {
      document.removeEventListener("mousedown", handleClickOutside);
    };
  }, []);

  // Escape closes the model list from the button or from an entry and gives
  // the focus back to the button.
  useEffect(() => {
    if (!isDropdownOpen) return undefined;
    const onKey = (e) => {
      if (e.key === "Escape" && dropdownRef.current?.contains(document.activeElement)) {
        e.preventDefault();
        e.stopPropagation();
        setIsDropdownOpen(false);
        dropdownTriggerRef.current?.focus();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [isDropdownOpen]);

  const isXs = tier === "xs";
  const isSm = tier === "sm" || tier === "xs";
  const isMd = tier === "md";
  const isNarrow = isSm || isXs;

  const handleApply = () => {
    onApply?.({ temperature, topP });
    setIsOpen(false);
  };

  const sliderBg = (value, max = 1) => {
    const pct = Math.round((value / max) * 100);
    return {
      background: `linear-gradient(to right, #25C08A 0%, #1EAB78 ${pct}%, rgba(255,255,255,0.06) ${pct}%, rgba(255,255,255,0.06) 100%)`,
    };
  };

  // Size-aware utility fragments
  const pad = isXs ? "p-3" : isSm ? "p-4" : "p-5";
  const titleText = isXs ? "text-[0.95rem]" : isSm ? "text-[1.02rem]" : "text-[1.15rem]";
  const pillPx = isXs ? "px-2.5" : isSm ? "px-3" : "px-3.5";
  const pillPy = isXs ? "py-1" : "py-1.5";
  const pillText = isXs ? "text-xs" : isSm ? "text-[0.8rem]" : "text-sm";
  const selectPadRight = isXs ? "pr-4" : "pr-5";
  const toggleSize = isXs
    ? "w-8 h-8 rounded-lg"
    : isSm
      ? "w-8 h-8 rounded-lg"
      : "w-9 h-9 rounded-xl";
  const labelText = isXs ? "text-[0.65rem]" : isSm ? "text-[0.7rem]" : "text-[0.72rem]";
  const statText = isXs ? "text-[10px]" : "text-[11px]";
  const primaryBtn = isXs
    ? "px-4 py-1.5 text-[0.8rem]"
    : isSm
      ? "px-4 py-1.5 text-[0.85rem]"
      : "px-5 py-2 text-[0.9rem]";
  const secondaryBtn = isXs
    ? "px-3.5 py-1.5 text-[0.78rem]"
    : isSm
      ? "px-4 py-1.5 text-[0.8rem]"
      : "px-4 py-2 text-sm";

  // Stack buttons on narrow widths
  const actionsLayout = isNarrow ? "flex-col items-stretch" : "flex-row items-center";

  // One-column layout when narrow; two columns otherwise
  const gridColsClass = isNarrow ? "grid-cols-1" : "md:grid-cols-2";

  return (
    <div
      ref={rootRef}
      className={[
        "hb-scope relative w-full rounded-[26px]",
        "border border-white/10",
        "bg-[rgba(22,40,36,0.45)] backdrop-blur-[18px] saturate-[1.4]",
        "shadow-[0_8px_30px_-4px_rgba(0,0,0,0.45),0_2px_6px_-1px_rgba(0,0,0,0.4),inset_0_1px_0_rgba(255,255,255,0.06)]",
        disabled ? "opacity-50 pointer-events-none select-none" : "",
        isXs ? "hb-xs" : isSm ? "hb-sm" : isMd ? "hb-md" : "hb-lg",
      ].join(" ")}
    >
      <style>{`
        .hb-scope input.hb-range { -webkit-appearance: none; appearance: none; height: 6px; border-radius: 999px; outline: none; }
        .hb-scope input.hb-range::-webkit-slider-thumb {
          -webkit-appearance: none; width: 18px; height: 18px; border-radius: 50%; border: 0; cursor: pointer;
          background: radial-gradient(circle at 30% 30%, #ffffff, #d9e4dd 60%, #b7c6c0 100%);
          box-shadow: 0 2px 6px rgba(0,0,0,0.45), 0 0 0 1px rgba(255,255,255,0.4), inset 0 1px 2px rgba(255,255,255,0.7);
          transition: transform .25s ease, box-shadow .25s ease;
        }
        /* Compact thumb sizes */
        .hb-scope.hb-sm input.hb-range::-webkit-slider-thumb { width: 16px; height: 16px; }
        .hb-scope.hb-xs input.hb-range::-webkit-slider-thumb { width: 14px; height: 14px; }
        .hb-scope input.hb-range:hover::-webkit-slider-thumb { transform: scale(1.07); }
        .hb-scope input.hb-range:active::-webkit-slider-thumb { transform: scale(.9); }
        .hb-scope input.hb-range:focus-visible::-webkit-slider-thumb {
          box-shadow: 0 0 0 4px rgba(37,192,138,0.35), 0 2px 6px rgba(0,0,0,0.55), inset 0 1px 2px rgba(255,255,255,0.8);
        }
        /* Firefox */
        .hb-scope input.hb-range::-moz-range-track { height: 6px; background: rgba(255,255,255,0.06); border-radius: 999px; }
        .hb-scope input.hb-range::-moz-range-thumb {
          width: 18px; height: 18px; border-radius: 50%; border: 0; cursor: pointer;
          background: radial-gradient(circle at 30% 30%, #ffffff, #d9e4dd 60%, #b7c6c0 100%);
          box-shadow: 0 2px 6px rgba(0,0,0,0.45), 0 0 0 1px rgba(255,255,255,0.4), inset 0 1px 2px rgba(255,255,255,0.7);
        }
        .hb-scope.hb-sm input.hb-range::-moz-range-thumb { width: 16px; height: 16px; }
        .hb-scope.hb-xs input.hb-range::-moz-range-thumb { width: 14px; height: 14px; }
        .hb-scope input.hb-range:focus-visible::-moz-range-thumb {
          box-shadow: 0 0 0 4px rgba(37,192,138,0.35), 0 2px 6px rgba(0,0,0,0.55), inset 0 1px 2px rgba(255,255,255,0.8);
        }
      `}</style>

      <div
        aria-hidden
        className="absolute inset-0 pointer-events-none rounded-[26px] mix-blend-overlay"
        style={{
          background: "linear-gradient(to bottom, rgba(255,255,255,0.18), rgba(255,255,255,0) 40%)",
        }}
      />

      <div className={`relative z-10 ${pad}`}>
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-3 flex-wrap min-w-0">
            <h3
              className={`${titleText} font-semibold tracking-tight text-[#F2F7F4] truncate`}
              title={t("chat:header.chatWith")}
            >
              {t("chat:header.chatWith")}
            </h3>

            <div
              ref={dropdownRef}
              className="relative inline-flex max-w-[100%]"
              onBlur={(e) => {
                // Tab leaving the button and its list closes the list.
                if (!e.currentTarget.contains(e.relatedTarget)) setIsDropdownOpen(false);
              }}
            >
              <button
                ref={dropdownTriggerRef}
                type="button"
                aria-label={t("chat:header.selectModel")}
                aria-controls={isDropdownOpen ? dropdownListId : undefined}
                aria-expanded={isDropdownOpen}
                onClick={() => !disabled && setIsDropdownOpen(!isDropdownOpen)}
                className={[
                  "inline-flex items-center rounded-lg max-w-full",
                  pillPx,
                  pillPy,
                  pillText,
                  "border transition",
                  "bg-white/5 hover:bg-white/10 border-white/10 hover:border-white/20",
                  "backdrop-blur-sm text-gray-100",
                  "cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60",
                ].join(" ")}
              >
                <span
                  className={[
                    "font-medium truncate",
                    selectPadRight,
                    isNarrow ? "max-w-[110px]" : "max-w-[150px]",
                  ].join(" ")}
                  title={currentModel}
                >
                  {currentModel || t("chat:header.selectModelPlaceholder")}
                </span>
                <ChevronDown
                  aria-hidden="true"
                  size={isXs ? 14 : 16}
                  className={`opacity-70 shrink-0 transition-transform ${
                    isDropdownOpen ? "rotate-180" : ""
                  }`}
                />
              </button>

              {/* Custom Dropdown */}
              {isDropdownOpen && (
                <div
                  id={dropdownListId}
                  className="absolute top-full left-0 right-0 mt-1 bg-[#2a2a2a] border border-white/20 rounded-lg shadow-lg z-50 max-h-60 overflow-y-auto"
                >
                  {models.map((m) => (
                    <button
                      key={m.id ?? m.name}
                      type="button"
                      className="block w-full px-3 py-2 text-left hover:bg-white/10 focus:outline-none focus-visible:bg-white/10 focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-emerald-400/60 text-gray-100 border-b border-white/10 last:border-b-0"
                      onClick={() => {
                        onModelChange?.(m.name);
                        setIsDropdownOpen(false);
                        dropdownTriggerRef.current?.focus();
                      }}
                    >
                      {m.name}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>

          <button
            type="button"
            aria-label={t("chat:header.toggleSettings")}
            onClick={() => setIsOpen((v) => !v)}
            className={[
              "inline-flex items-center justify-center",
              toggleSize,
              "bg-white/5 hover:bg-white/10 border border-white/10 hover:border-white/20",
              "text-gray-300 hover:text-emerald-400 transition",
              "shrink-0",
            ].join(" ")}
          >
            <SlidersHorizontal size={isXs ? 16 : 18} />
          </button>
        </div>

        <AnimatePresence initial={false}>
          {isOpen && (
            <motion.div
              key="controls"
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: "auto" }}
              exit={{ opacity: 0, height: 0 }}
              transition={{ type: "tween", duration: 0.3 }}
              className="overflow-hidden"
            >
              <div className={`mt-6 grid gap-6 ${gridColsClass}`}>
                <div className="flex flex-col gap-6">
                  <div className="relative">
                    <div className="flex items-center gap-1.5 mb-1">
                      <span
                        className={`${labelText} uppercase tracking-wide font-semibold text-gray-300/80`}
                      >
                        {t("chat:header.creativity")}
                      </span>
                      <TooltipIcon
                        id="temperature"
                        side={isNarrow ? "bottom-right" : "right"}
                        isXs={isXs}
                        isSm={isSm}
                      />
                      {/* Backend accepts 0-2; values above 1.0 get an amber tint
                          as a light "high creativity" cue (no redesign). */}
                      <span
                        className={`ml-auto ${statText} font-semibold px-2 py-0.5 rounded-md border ${
                          temperature > 1
                            ? "text-amber-200/90 bg-amber-500/10 border-amber-400/30"
                            : "text-emerald-200/90 bg-emerald-500/10 border-emerald-400/25"
                        }`}
                      >
                        {formatNumber(temperature, TWO_DECIMALS)}
                      </span>
                    </div>

                    <div className="relative pt-1">
                      <input
                        type="range"
                        min="0"
                        max="2"
                        step="0.01"
                        value={temperature}
                        onChange={(e) => {
                          const value = parseFloat(e.target.value);
                          setTemperature(value);
                          onLiveChange?.({ temperature: value, topP });
                        }}
                        className="hb-range w-full rounded-full bg-white/5 cursor-pointer"
                        style={sliderBg(temperature, 2)}
                      />
                    </div>
                  </div>

                  <div className="relative">
                    <div className="flex items-center gap-1.5 mb-1">
                      <span
                        className={`${labelText} uppercase tracking-wide font-semibold text-gray-300/80`}
                      >
                        {t("chat:header.diversity")}
                      </span>
                      <TooltipIcon id="top-p" side="right" isXs={isXs} isSm={isSm} />
                      <span
                        className={`ml-auto ${statText} font-semibold text-emerald-200/90 bg-emerald-500/10 px-2 py-0.5 rounded-md border border-emerald-400/25`}
                      >
                        {formatNumber(topP, TWO_DECIMALS)}
                      </span>
                    </div>

                    <div className="relative pt-1">
                      <input
                        type="range"
                        min="0"
                        max="1"
                        step="0.01"
                        value={topP}
                        onChange={(e) => {
                          const value = parseFloat(e.target.value);
                          setTopP(value);
                          onLiveChange?.({ temperature, topP: value });
                        }}
                        className="hb-range w-full rounded-full bg-white/5 cursor-pointer"
                        style={sliderBg(topP)}
                      />
                    </div>
                  </div>
                </div>

                <div className="flex flex-col justify-center gap-6">
                  <div className={`flex ${actionsLayout} gap-3 w-full`}>
                    <div
                      className={`flex ${
                        isNarrow ? "items-center gap-2" : "items-center gap-2"
                      } w-full`}
                    >
                      <button
                        type="button"
                        onClick={onCustomizePrompt}
                        className={[
                          "rounded-md font-semibold",
                          primaryBtn,
                          "bg-emerald-800 hover:bg-emerald-900 text-white",
                          "border border-white/20 shadow",
                          "transition active:scale-95",
                          isNarrow ? "flex-1" : "",
                        ].join(" ")}
                      >
                        {t("chat:header.customizePrompt")}
                      </button>
                      <div>
                        <TooltipIcon id="prompt" side="top-left" isXs={isXs} isSm={isSm} />
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={handleApply}
                      className={[
                        "rounded-lg font-semibold",
                        secondaryBtn,
                        "bg-white/10 hover:bg-white/15 text-gray-100",
                        "border border-white/20 backdrop-blur-sm shadow-sm",
                        "transition active:scale-95",
                        isNarrow ? "w-full" : "ml-auto",
                      ].join(" ")}
                    >
                      {t("chat:header.apply")}
                    </button>
                  </div>
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
}

HeaderBar.propTypes = {
  initialTemperature: PropTypes.number,
  initialTopP: PropTypes.number,
  onApply: PropTypes.func.isRequired,
  onLiveChange: PropTypes.func.isRequired,
  onCustomizePrompt: PropTypes.func.isRequired,
  disabled: PropTypes.bool,
  models: PropTypes.arrayOf(
    PropTypes.shape({
      id: PropTypes.oneOfType([PropTypes.string, PropTypes.number]).isRequired,
      name: PropTypes.string.isRequired,
    })
  ),
  currentModel: PropTypes.string,
  onModelChange: PropTypes.func,
};
