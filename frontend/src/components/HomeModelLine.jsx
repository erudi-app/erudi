import React, { useRef } from "react";
import PropTypes from "prop-types";
import { Laptop, SlidersHorizontal } from "lucide-react";
import { useTranslation } from "react-i18next";
import ModelPicker from "./ModelPicker";
import ProviderIcon, { PROVIDER_SHAPE } from "./ProviderIcon";

// The reasoning levels the line names (`chat:home.effort.<level>`); a value
// the line does not know shows nothing rather than a raw key.
const EFFORT_LEVELS = new Set(["none", "low", "medium", "high", "xhigh"]);

/**
 * The discreet line under the home page's composer: the model the new
 * conversation starts with (the installed models' picker, `ModelPicker`),
 * where it runs ("On this computer", or its cloud `provider`), its reasoning effort (opens the effort
 * popup, `onOpenEffort`) and the settings icon (opens the conversation
 * settings window, `onOpenSettings`).
 *
 * `leading`: what stands at its left end (the folder the conversation works in).
 *
 * `attention`: no model is picked; the picker's red "Please select a model"
 * and the outlined settings icon say so, as in a conversation's header.
 */
export default function HomeModelLine({
  modelName,
  provider = null,
  attention = false,
  models,
  currentModelId,
  onPickModel,
  effort,
  onOpenEffort,
  onOpenSettings,
  leading = null,
}) {
  const { t } = useTranslation();
  const settingsRef = useRef(null);

  return (
    <div className="relative mt-3 px-2">
      <div
        data-testid="home-model-line"
        className="flex flex-wrap items-center justify-end gap-x-4 gap-y-1 text-sm"
      >
        {leading && <div className="mr-auto">{leading}</div>}
        <ModelPicker
          modelName={modelName}
          attention={attention}
          models={models}
          currentId={currentModelId}
          onPick={onPickModel}
          fallbackFocusRef={settingsRef}
          testId="home-model-picker"
        />
        <span
          data-testid="home-model-place"
          className="inline-flex items-center gap-1.5 text-gray-400"
        >
          {provider ? (
            <ProviderIcon reach={provider.reach} className="w-3.5 h-3.5" />
          ) : (
            <Laptop aria-hidden className="w-3.5 h-3.5" />
          )}
          {provider ? provider.name : t("chat:home.onThisComputer")}
        </span>
        {EFFORT_LEVELS.has(effort) && (
          <button
            type="button"
            data-testid="home-effort"
            title={t("chat:config.effort.label")}
            onClick={onOpenEffort}
            className="rounded-lg px-1.5 -mx-1.5 text-gray-200 hover:bg-white/10 focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60"
          >
            {t(`chat:home.effort.${effort}`)}
          </button>
        )}
        <button
          ref={settingsRef}
          type="button"
          data-testid="conversation-settings-button"
          aria-label={t("chat:conversationHeader.settings")}
          aria-haspopup="dialog"
          title={t("chat:conversationHeader.settings")}
          onClick={onOpenSettings}
          className={[
            "inline-flex items-center justify-center shrink-0 w-9 h-9 rounded-xl",
            "bg-white/5 hover:bg-white/10 border transition",
            "focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60",
            attention
              ? "border-red-500/60 text-red-300"
              : "border-white/10 hover:border-white/20 text-gray-300 hover:text-emerald-400",
          ].join(" ")}
        >
          <SlidersHorizontal size={18} aria-hidden />
        </button>
      </div>
      <span aria-live="polite" className="sr-only">
        {attention ? t("chat:conversationHeader.pickerAttention") : ""}
      </span>
    </div>
  );
}

HomeModelLine.propTypes = {
  modelName: PropTypes.string,
  provider: PROVIDER_SHAPE,
  attention: PropTypes.bool,
  models: PropTypes.array.isRequired,
  currentModelId: PropTypes.oneOfType([PropTypes.string, PropTypes.number]),
  onPickModel: PropTypes.func.isRequired,
  effort: PropTypes.string,
  onOpenEffort: PropTypes.func.isRequired,
  onOpenSettings: PropTypes.func.isRequired,
  leading: PropTypes.node,
};
