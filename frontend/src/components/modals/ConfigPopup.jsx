import React, { useId, useRef, useState } from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import ModalShell from "./ModalShell";
import HelpTip from "../HelpTip";
import DiffersMark, { NO_VALUE } from "../DiffersMark";
import RangeSlider from "../RangeSlider";
import ToggleSwitch from "../ToggleSwitch";
import EffortSlider from "../EffortSlider";
import ModelPicker from "../ModelPicker";
import UnloadModelButton from "../UnloadModelButton";
import ConversationPermissions, {
  CONVERSATIONS_SHAPE,
  DraftPermissionMode,
} from "../permissions/ConversationPermissions";
import ConversationMcp from "../mcp/ConversationMcp";
import ConversationMemory from "../memory/ConversationMemory";
import { formatNumber } from "../../i18n/format";
import { COMPACTION_THRESHOLDS, formatCompactionThreshold } from "../../utils/compactionThreshold";
import { webSearchUnavailabilityReason } from "../../utils/modelCapabilities";
import { hasNoPublisherRecommendation } from "../../utils/samplingDefaults";

// Creativity / diversity read-outs: two decimals in the active locale.
const TWO_DECIMALS = { minimumFractionDigits: 2, maximumFractionDigits: 2 };

const hasValue = (value) => value !== null && value !== undefined;

const WEB_SEARCH_REASON_KEYS = {
  incapable: "chat:config.webSearch.unavailable",
  unverified: "chat:config.webSearch.unverified",
};

/** A field row: its label, the `?` beside it, and the control. */
export function Field({ label, help, labelFor, aside, children }) {
  const { t } = useTranslation();
  return (
    <div>
      <div className="flex items-center gap-1.5 mb-1.5">
        <label
          htmlFor={labelFor}
          className="text-[0.72rem] uppercase tracking-wide font-semibold text-gray-300/80"
        >
          {label}
        </label>
        <HelpTip label={t("chat:config.help", { field: label })} text={help} />
        {aside && <div className="ml-auto">{aside}</div>}
      </div>
      {children}
    </div>
  );
}

Field.propTypes = {
  label: PropTypes.string.isRequired,
  help: PropTypes.string.isRequired,
  labelFor: PropTypes.string,
  aside: PropTypes.node,
  children: PropTypes.node,
};

/** The failed-save line every settings popup shows. */
export function SaveFailedNotice({ shown }) {
  const { t } = useTranslation();
  if (!shown) return null;
  return (
    <p role="alert" className="mt-4 text-xs text-red-300/90">
      {t("chat:config.saveFailed")}
    </p>
  );
}

SaveFailedNotice.propTypes = { shown: PropTypes.bool };

/**
 * The conversation settings window (/config, #609, and the header's settings
 * icon): every adjustable value of the conversation, or of the draft on the
 * new-conversation page, or of every panel of the Arena at once
 * (`settings.everyPanel`, `useEveryPanelSettings`: a value the panels do not
 * share is undefined, shown as a dash, and any change is every panel's), each
 * saved through the settings hook as it changes. No Apply button.
 *
 * Its Model section comes first: the same picker as the header's "You are
 * chatting with <model>" (`models`, `onPickModel`, the page's own pick, locked
 * by `modelLocked`; `modelAttention` when the conversation has no usable
 * model), and the Unload button of the model in memory (`UnloadModelButton`,
 * read again when `unloadRefreshKey` changes). Then Effort and the other
 * values. In a conversation (never on the new-conversation draft,
 * `conversations` null), its Permissions section: the conversation's mode and
 * own rules (`ConversationPermissions`, with `onModePicked`;
 * `onPermissionsSettled` when a mode change refused a waiting card); on the
 * draft, the new conversation's mode alone (`DraftPermissionMode`, carried by
 * the creation). Then its MCP servers (`ConversationMcp`, #543): the
 * conversation's switches, or the draft's (`draftMcpChoices`), carried by the
 * creation too. With `hasMemory` (not in the Arena nor in an ephemeral
 * conversation), its Memory section (`ConversationMemory`; `onSeeNotes` opens
 * the memory window in place of this one). At the bottom, "Save as defaults for <model>" (#704) hands
 * over to `onSaveAsDefaults`, which opens the same popup as /config global: the
 * same save and the same confirmation. The instructions being edited are saved
 * first, so the defaults carry what is on screen.
 */
export default function ConfigPopup({
  isOpen,
  onClose,
  settings,
  model,
  models,
  onPickModel,
  modelLocked = false,
  modelAttention = false,
  unloadRefreshKey,
  onSaveAsDefaults,
  saveAsDefaultsDisabled = false,
  conversations = null,
  onPermissionsSettled,
  onModePicked,
  hasMemory = false,
  onSeeNotes,
}) {
  const { t } = useTranslation();
  const { values, setField, saveFailed, isDraft, everyPanel } = settings;
  const modelSectionRef = useRef(null);
  const ids = {
    temperature: useId(),
    topP: useId(),
    threshold: useId(),
    instructions: useId(),
  };

  // The instructions are edited locally and saved on Save.
  const [instructions, setInstructions] = useState(values.custom_prompt ?? "");
  const [instructionsEdited, setInstructionsEdited] = useState(false);
  // Re-read whenever the saved value changes or the popup opens or closes:
  // adjusted while rendering, so no render shows the stale text.
  const savedInstructions = values.custom_prompt ?? "";
  const [seenInstructions, setSeenInstructions] = useState({
    saved: savedInstructions,
    isOpen,
  });
  if (seenInstructions.saved !== savedInstructions || seenInstructions.isOpen !== isOpen) {
    setSeenInstructions({ saved: savedInstructions, isOpen });
    setInstructions(savedInstructions);
    setInstructionsEdited(false);
  }

  const webSearchReason = settings.webSearchReason ?? webSearchUnavailabilityReason(model);
  const webSearchHelp = webSearchReason
    ? t(WEB_SEARCH_REASON_KEYS[webSearchReason])
    : t("chat:config.webSearch.help");

  const setEffort = (level) => setField("reasoning_effort", level);
  // A cloud model's (#901): what it takes of the values below depends on it.
  const provider = model?.provider ?? null;
  const setTemperature = (value) => setField("temperature", value);
  const setTopP = (value) => setField("top_p", value);
  const setWebSearch = (next) => setField("web_search_enabled", next);
  const setGlobalMemory = (next) => setField("global_memory_enabled", next);
  const setThreshold = (e) => setField("compaction_threshold", Number(e.target.value));
  // The instructions are saved on Save, when the editor loses the focus, and
  // when the popup closes with an edit in it: never lost on close. Whether
  // they changed is decided against the live value at call time, so a blur
  // of the exiting editor after a close never saves the same text twice.
  // Instructions the panels do not share are all cleared by Save alone, once
  // the editor was used: leaving it empty is not asking for it.
  const instructionsDiffer = values.custom_prompt === undefined;
  const saveInstructions = () => {
    const saved = settings.getValues().custom_prompt;
    if (saved !== null && instructions !== (saved ?? "")) setField("custom_prompt", instructions);
  };
  const saveOrClearInstructions = () => {
    if (instructionsDiffer && instructions === "") setField("custom_prompt", "");
    else saveInstructions();
  };
  const close = () => {
    saveInstructions();
    onClose();
  };
  const saveAsDefaults = () => {
    saveInstructions();
    onSaveAsDefaults();
  };

  const modelLabel = t("chat:config.model.label");
  const effortLabel = t("chat:config.effort.label");
  const webSearchLabel = t("chat:config.webSearch.label");
  const creativityLabel = t("chat:config.creativity.label");
  const diversityLabel = t("chat:config.diversity.label");
  const thresholdLabel = t("chat:config.threshold.label");
  const instructionsLabel = t("chat:config.instructions.label");

  return (
    <ModalShell
      isOpen={isOpen}
      onClose={close}
      title={t(everyPanel ? "arena:everyPanel.title" : "chat:config.title")}
      subtitle={
        everyPanel
          ? t("arena:everyPanel.settings")
          : t(isDraft ? "chat:config.subtitleDraft" : "chat:config.subtitle")
      }
      width="max-w-2xl"
    >
      <div className="grid gap-6 md:grid-cols-2">
        <div className="flex flex-col gap-6">
          {/* The window opens on the reasoning effort, as before this
              section came (`data-initial-focus-skip`); the section takes the
              focus when its picker locks with its list open. */}
          <section
            ref={modelSectionRef}
            aria-label={modelLabel}
            data-testid="conversation-settings-model"
            data-initial-focus-skip=""
            tabIndex={-1}
            className="outline-none"
          >
            <Field label={modelLabel} help={t("chat:config.model.help")}>
              <ModelPicker
                variant="field"
                testId="conversation-settings-model-picker"
                modelName={model?.name ?? (everyPanel ? t("arena:everyPanel.modelsDiffer") : "")}
                attention={modelAttention}
                models={models}
                currentId={values.llm_id}
                onPick={onPickModel}
                disabled={modelLocked}
                fallbackFocusRef={modelSectionRef}
              />
              <div className="mt-2 flex justify-end empty:hidden">
                <UnloadModelButton refreshKey={unloadRefreshKey} />
              </div>
            </Field>
          </section>

          <Field
            label={effortLabel}
            help={t("chat:config.effort.help")}
            aside={<DiffersMark value={values.reasoning_effort} />}
          >
            <EffortSlider
              value={values.reasoning_effort}
              onChange={setEffort}
              label={effortLabel}
            />
          </Field>

          {provider?.protocol === "anthropic" ? (
            <p data-testid="sampling-by-provider" className="text-[12px] text-gray-400">
              {t("chat:cloud.samplingFixed", { provider: provider.name })}
            </p>
          ) : (
            <>
              <Field
                label={creativityLabel}
                help={t("chat:config.creativity.help")}
                labelFor={ids.temperature}
                aside={
                  <span
                    className={`text-[11px] font-semibold px-2 py-0.5 rounded-md border ${
                      values.temperature > 1
                        ? "text-amber-200/90 bg-amber-500/10 border-amber-400/30"
                        : "text-emerald-200/90 bg-emerald-500/10 border-emerald-400/25"
                    }`}
                  >
                    {hasValue(values.temperature)
                      ? formatNumber(values.temperature, TWO_DECIMALS)
                      : NO_VALUE}
                  </span>
                }
              >
                <RangeSlider
                  id={ids.temperature}
                  label={creativityLabel}
                  value={values.temperature}
                  max={2}
                  step={0.01}
                  onChange={setTemperature}
                />
              </Field>

              <Field
                label={diversityLabel}
                help={t("chat:config.diversity.help")}
                labelFor={ids.topP}
                aside={
                  <span className="text-[11px] font-semibold text-emerald-200/90 bg-emerald-500/10 px-2 py-0.5 rounded-md border border-emerald-400/25">
                    {hasValue(values.top_p) ? formatNumber(values.top_p, TWO_DECIMALS) : NO_VALUE}
                  </span>
                }
              >
                <RangeSlider
                  id={ids.topP}
                  label={diversityLabel}
                  value={values.top_p}
                  max={1}
                  step={0.01}
                  onChange={setTopP}
                />
              </Field>
            </>
          )}
          {provider && provider.protocol !== "anthropic" && (
            <p className="-mt-3 text-[11px] leading-snug text-gray-400/80">
              {t("chat:cloud.samplingUntouched", { provider: provider.name })}
            </p>
          )}
          {hasNoPublisherRecommendation(model) && (
            <p className="-mt-3 text-[11px] leading-snug text-gray-400/80">
              {t("chat:config.noPublisherRecommendation")}
            </p>
          )}
        </div>

        <div className="flex flex-col gap-6">
          <Field
            label={webSearchLabel}
            help={webSearchHelp}
            aside={
              <span className="flex items-center gap-2">
                <DiffersMark value={values.web_search_enabled} />
                <ToggleSwitch
                  checked={values.web_search_enabled === true}
                  differs={values.web_search_enabled === undefined}
                  onChange={setWebSearch}
                  label={webSearchLabel}
                  disabled={webSearchReason !== null || values.web_search_enabled === null}
                />
              </span>
            }
          >
            {settings.webSearchPartial && (
              <p className="text-[11px] leading-snug text-gray-400/80">
                {t("arena:everyPanel.webSearchPartial")}
              </p>
            )}
          </Field>

          <Field
            label={thresholdLabel}
            help={t("chat:config.threshold.help")}
            labelFor={ids.threshold}
            aside={
              <select
                id={ids.threshold}
                aria-label={thresholdLabel}
                value={values.compaction_threshold ?? ""}
                disabled={values.compaction_threshold === null}
                onChange={setThreshold}
                className="text-[11px] font-semibold rounded-md border border-emerald-400/25 bg-emerald-500/10 text-emerald-200/90 pl-2 pr-7 py-1 focus:outline-none focus:border-emerald-400/50 transition-colors cursor-pointer"
              >
                {!hasValue(values.compaction_threshold) && (
                  <option value="" disabled hidden>
                    {values.compaction_threshold === undefined
                      ? t("arena:everyPanel.differ")
                      : NO_VALUE}
                  </option>
                )}
                {COMPACTION_THRESHOLDS.map((threshold) => (
                  <option key={threshold} value={threshold}>
                    {formatCompactionThreshold(threshold)}
                  </option>
                ))}
              </select>
            }
          />

          <Field
            label={instructionsLabel}
            help={t("chat:config.instructions.help")}
            labelFor={ids.instructions}
          >
            <textarea
              id={ids.instructions}
              aria-label={instructionsLabel}
              value={instructions}
              disabled={values.custom_prompt === null}
              onChange={(e) => {
                setInstructions(e.target.value);
                setInstructionsEdited(true);
              }}
              onBlur={saveInstructions}
              placeholder={t(
                instructionsDiffer
                  ? "arena:everyPanel.instructionsDiffer"
                  : "chat:config.instructions.placeholder"
              )}
              className={[
                "w-full h-28 rounded-2xl resize-none",
                "bg-white/10 border border-white/20",
                "px-4 py-3 text-sm text-gray-100 placeholder-gray-400",
                "focus:outline-none focus:ring-2 focus:ring-emerald-400/60 focus:border-emerald-400/60",
                "custom-scroll",
              ].join(" ")}
            />
            <div className="mt-2 flex justify-end">
              <button
                type="button"
                onClick={saveOrClearInstructions}
                disabled={
                  values.custom_prompt === null ||
                  (instructions === savedInstructions &&
                    !(instructionsDiffer && instructionsEdited))
                }
                className="rounded-full px-4 py-1.5 text-sm font-semibold bg-emerald-500 hover:bg-emerald-600 text-[#0f2f25] border border-white/20 shadow transition active:scale-95 disabled:opacity-40 disabled:cursor-not-allowed"
              >
                {t("chat:config.instructions.save")}
              </button>
            </div>
          </Field>
        </div>
      </div>
      {isDraft && isOpen && (
        <div className="mt-6 border-t border-white/10 pt-5">
          <DraftPermissionMode
            value={settings.draftPermissionMode ?? null}
            onChange={settings.setDraftPermissionMode}
          />
        </div>
      )}
      {conversations !== null && isOpen && (
        <div className="mt-6 border-t border-white/10 pt-5">
          <ConversationPermissions
            conversations={conversations}
            onSettled={onPermissionsSettled}
            onModePicked={onModePicked}
            onNavigate={close}
          />
        </div>
      )}
      {isOpen && (
        <div className="mt-6 border-t border-white/10 pt-5">
          <ConversationMcp
            conversations={conversations}
            choices={settings.draftMcpChoices}
            onChoices={settings.setDraftMcpChoices}
            onNavigate={close}
          />
        </div>
      )}
      {hasMemory && isOpen && (
        <div className="mt-6 border-t border-white/10 pt-5">
          <ConversationMemory
            conversationId={conversations?.[0].id ?? null}
            enabled={values.global_memory_enabled !== false}
            onChange={setGlobalMemory}
            cloud={Boolean(provider)}
            onSeeNotes={() => {
              saveInstructions();
              onSeeNotes();
            }}
          />
        </div>
      )}
      <SaveFailedNotice shown={saveFailed} />
      {onSaveAsDefaults && (
        <div className="mt-6 flex flex-wrap items-center justify-between gap-3 border-t border-white/10 pt-4">
          <p className="text-xs text-gray-400">{t("chat:config.saveAsDefaults.hint")}</p>
          <button
            type="button"
            disabled={!model || saveAsDefaultsDisabled}
            onClick={saveAsDefaults}
            className="rounded-full px-4 py-1.5 text-sm font-semibold bg-white/10 hover:bg-white/15 text-gray-100 border border-white/20 transition active:scale-95 disabled:opacity-40 disabled:cursor-not-allowed"
          >
            {t("chat:config.saveAsDefaults.label", { model: model?.name ?? "" })}
          </button>
        </div>
      )}
    </ModalShell>
  );
}

ConfigPopup.propTypes = {
  isOpen: PropTypes.bool.isRequired,
  onClose: PropTypes.func.isRequired,
  settings: PropTypes.shape({
    values: PropTypes.object.isRequired,
    setField: PropTypes.func.isRequired,
    getValues: PropTypes.func.isRequired,
    saveFailed: PropTypes.bool,
    isDraft: PropTypes.bool,
    everyPanel: PropTypes.bool,
    webSearchReason: PropTypes.string,
    webSearchPartial: PropTypes.bool,
    draftPermissionMode: PropTypes.string,
    setDraftPermissionMode: PropTypes.func,
    draftMcpChoices: PropTypes.array,
    setDraftMcpChoices: PropTypes.func,
  }).isRequired,
  model: PropTypes.object,
  models: PropTypes.array.isRequired,
  onPickModel: PropTypes.func.isRequired,
  modelLocked: PropTypes.bool,
  modelAttention: PropTypes.bool,
  unloadRefreshKey: PropTypes.oneOfType([PropTypes.string, PropTypes.number]),
  onSaveAsDefaults: PropTypes.func,
  saveAsDefaultsDisabled: PropTypes.bool,
  conversations: CONVERSATIONS_SHAPE,
  onPermissionsSettled: PropTypes.func,
  onModePicked: PropTypes.func,
  hasMemory: PropTypes.bool,
  onSeeNotes: PropTypes.func,
};
