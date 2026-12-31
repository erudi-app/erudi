import React, { useRef, useState } from "react";
import PropTypes from "prop-types";
import { Folder, FolderX, Hourglass, SlidersHorizontal } from "lucide-react";
import { Trans, useTranslation } from "react-i18next";
import { leavesComputer } from "../utils/cloudModels";
import ModelPicker from "./ModelPicker";
import ProviderIcon, { PROVIDER_SHAPE } from "./ProviderIcon";

/**
 * The header of a conversation and of the new-conversation page (#585): a
 * "You are chatting with <model>" line whose model name is a picker of the
 * installed models (#704, `ModelPicker`: `models`, `currentModelId`,
 * `onPickModel`, locked by `modelLocked`), and a settings icon that opens the
 * conversation settings window (`onOpenSettings`, the page's /config;
 * `settingsDisabled` while a compaction runs).
 *
 * `ephemeral` (#428) adds a badge beside the line: the conversation is
 * deleted when the user leaves it.
 *
 * `folder` (#541, `{path, name, parent}`) is the folder the conversation works
 * in: a button under the line opens it (`onOpenFolder`), or says it is not
 * there (`folderMissing`).
 *
 * `provider` (#901) is the cloud provider of the model: named beside it, and,
 * unless it runs on this very computer, a line says that the conversation
 * leaves the computer: the whole of it, what was said on a local model included.
 *
 * `attention` is the orphaned-conversation state (#225): the model is gone,
 * the line is replaced by a red "Please select a model" that is the picker's
 * button, and the settings icon is outlined red; both stay usable although
 * the composer is blocked.
 */
export default function ConversationHeader({
  modelName,
  provider = null,
  attention = false,
  models,
  currentModelId,
  onPickModel,
  modelLocked = false,
  onOpenSettings,
  settingsDisabled = false,
  saveFailed = false,
  ephemeral = false,
  folder = null,
  folderMissing = false,
  onOpenFolder = null,
}) {
  const { t } = useTranslation();
  const settingsRef = useRef(null);
  // Where the picker's list is drawn: beside the heading, never inside it.
  const [menuHost, setMenuHost] = useState(null);
  const picker = (
    <ModelPicker
      modelName={modelName}
      attention={attention}
      models={models}
      currentId={currentModelId}
      onPick={onPickModel}
      disabled={modelLocked}
      menuHost={menuHost}
      fallbackFocusRef={settingsRef}
      testId="conversation-model-picker"
    />
  );

  return (
    <div
      className={[
        "relative w-full rounded-[26px]",
        "border border-white/10",
        "bg-[rgba(22,40,36,0.45)] backdrop-blur-[18px] saturate-[1.4]",
        "shadow-[0_8px_30px_-4px_rgba(0,0,0,0.45),0_2px_6px_-1px_rgba(0,0,0,0.4),inset_0_1px_0_rgba(255,255,255,0.06)]",
      ].join(" ")}
    >
      <div
        aria-hidden
        className="absolute inset-0 pointer-events-none rounded-[26px] mix-blend-overlay"
        style={{
          background: "linear-gradient(to bottom, rgba(255,255,255,0.18), rgba(255,255,255,0) 40%)",
        }}
      />
      <div className="relative z-10 p-5">
        <div className="flex items-center justify-between gap-3">
          <div className="relative min-w-0">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
              <h3 className="break-words text-[1.15rem] font-semibold tracking-tight text-[#F2F7F4]">
                {/* One tree for both states, the picker in the same slot: the
                  orphaned line is the slot alone (`gap` keeps its place), so
                  the button is never remounted and keeps the focus. */}
                <Trans
                  i18nKey={
                    attention
                      ? "chat:conversationHeader.attentionLine"
                      : "chat:conversationHeader.chattingWith"
                  }
                  components={{ model: picker, gap: <span aria-hidden /> }}
                />
              </h3>
              {provider && (
                <span
                  data-testid="conversation-provider"
                  className="inline-flex min-w-0 items-center gap-1.5 text-sm text-gray-400"
                >
                  <ProviderIcon reach={provider.reach} />
                  <span className="truncate">{provider.name}</span>
                </span>
              )}
              {ephemeral && (
                <span
                  title={t("chat:ephemeral.badgeHint")}
                  className="inline-flex shrink-0 items-center gap-1 text-[10px] uppercase tracking-wide text-sky-300/90 border border-sky-400/40 rounded px-1.5 py-0.5"
                >
                  <Hourglass size={11} aria-hidden />
                  {t("chat:ephemeral.badge")}
                </span>
              )}
            </div>
            {leavesComputer(provider) && (
              <p
                data-testid="conversation-leaves"
                className="mt-1.5 flex items-start gap-2 text-[13px] leading-snug text-gray-400"
              >
                <ProviderIcon reach={provider.reach} className="mt-0.5 h-3.5 w-3.5" />
                {t("chat:cloud.leaves", { provider: provider.name })}
              </p>
            )}
            {folder && (
              <button
                type="button"
                data-testid="conversation-folder"
                data-missing={folderMissing}
                disabled={folderMissing}
                title={folder.path}
                aria-label={
                  folderMissing
                    ? t("chat:folder.missing", { name: folder.name })
                    : t("chat:folder.open", { name: folder.name })
                }
                onClick={onOpenFolder ?? undefined}
                className={[
                  "mt-1 -mx-1.5 inline-flex max-w-full items-center gap-1.5 rounded-lg px-1.5 py-0.5 text-sm",
                  "focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60",
                  folderMissing
                    ? "cursor-default text-amber-200"
                    : "text-gray-300 hover:bg-white/10 hover:text-gray-100",
                ].join(" ")}
              >
                {folderMissing ? (
                  <FolderX aria-hidden className="h-[15px] w-[15px] shrink-0" />
                ) : (
                  <Folder aria-hidden className="h-[15px] w-[15px] shrink-0" />
                )}
                <span className="truncate">
                  {folderMissing ? t("chat:folder.missing", { name: folder.name }) : folder.name}{" "}
                  {!folderMissing && (
                    <span className="mono text-[11px] text-[var(--ink-faint)]">
                      {folder.parent}
                    </span>
                  )}
                </span>
              </button>
            )}
            <span aria-live="polite" className="sr-only">
              {attention ? t("chat:conversationHeader.pickerAttention") : ""}
            </span>
            <div ref={setMenuHost} />
          </div>
          <button
            ref={settingsRef}
            type="button"
            data-testid="conversation-settings-button"
            aria-label={t("chat:conversationHeader.settings")}
            aria-haspopup="dialog"
            title={t("chat:conversationHeader.settings")}
            disabled={settingsDisabled}
            onClick={onOpenSettings}
            className={[
              "inline-flex items-center justify-center shrink-0 w-9 h-9 rounded-xl",
              "bg-white/5 hover:bg-white/10 border transition",
              "disabled:opacity-40 disabled:cursor-not-allowed",
              attention
                ? "border-red-500/60 text-red-300"
                : "border-white/10 hover:border-white/20 text-gray-300 hover:text-emerald-400",
            ].join(" ")}
          >
            <SlidersHorizontal size={18} aria-hidden />
          </button>
        </div>
        {saveFailed && (
          <p role="alert" className="mt-2 text-xs text-red-300/90">
            {t("chat:config.saveFailed")}
          </p>
        )}
      </div>
    </div>
  );
}

ConversationHeader.propTypes = {
  modelName: PropTypes.string,
  provider: PROVIDER_SHAPE,
  attention: PropTypes.bool,
  models: PropTypes.array.isRequired,
  currentModelId: PropTypes.oneOfType([PropTypes.string, PropTypes.number]),
  onPickModel: PropTypes.func.isRequired,
  modelLocked: PropTypes.bool,
  onOpenSettings: PropTypes.func.isRequired,
  settingsDisabled: PropTypes.bool,
  saveFailed: PropTypes.bool,
  ephemeral: PropTypes.bool,
  folder: PropTypes.shape({
    path: PropTypes.string.isRequired,
    name: PropTypes.string.isRequired,
    parent: PropTypes.string,
  }),
  folderMissing: PropTypes.bool,
  onOpenFolder: PropTypes.func,
};
